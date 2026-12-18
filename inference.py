from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from vector_retriever import get_similar_meditation
from vector_retriever_chatbot import get_similar_chat_snippet
import torch
import os
import re

# ✅ Setup paths
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "llama3-base-model")
adapter_path = os.path.join(base_dir, "llama3-chatbot-peft")

# ✅ Load model & tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
base_model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    local_files_only=True
)
model = PeftModel.from_pretrained(
    base_model,
    adapter_path,
    local_files_only=True
)
model.eval()

# ✅ Generation settings
top_p = 0.9

# ✅ Suicide message block
suicide_support_message = (
    "<br><br><strong>💛 You are not alone, and you matter.</strong><br>"
    "If you're feeling overwhelmed, please consider talking to someone you trust or a trained professional.<br>"
    "🔍 You can find confidential support at:<br>"
    '<a href="https://findahelpline.com/countries/in/topics/suicidal-thoughts" target="_blank" rel="noopener noreferrer">🔗 Find a Helpline (India)</a><br>'
    '<a href="https://www.aasra.info/contact.html" target="_blank" rel="noopener noreferrer">🔗 AASRA Suicide Prevention</a>'
)

# ✅ Suicidal intent patterns
suicide_patterns = [
    r"kill myself", r"want to die", r"end my life", r"commit suicide",
    r"hurting myself", r"thinking of suicide", r"jump off", r"overdose",
    r"suicidal thoughts", r"i'm suicidal", r"can't go on", r"not worth living",
    r"cut myself", r"i wanna die", r"i want to die", r"bridge.*only way",
    r"i give up", r"no one will miss me", r"life is pointless",
    r"i hate living", r"nothing matters", r"ending it all"
]

def detect_suicidal_intent(user_input: str) -> bool:
    text = user_input.lower()
    return any(re.search(p, text) for p in suicide_patterns)

def is_greeting_or_name_query(text: str) -> bool:
    text = text.lower().strip()
    common_phrases = [
        "who are you", "what's your name", "who is this", "your name", "are you a bot", "are you real"
    ]
    if any(phrase in text for phrase in common_phrases):
        return True

    time_based_greetings = [
        "good morning", "good night", "good evening", "good afternoon"
    ]
    if any(greet in text for greet in time_based_greetings):
        return True

    greeting_patterns = [
        r"h+i+!?\.?$", r"he+y+!?\.?$", r"hello+!?\.?$", r"h+e*l+o+!?\.?$",
        r"oi+!?\.?$", r"hl+w+!?\.?$", r"yo+!?\.?$"
    ]
    return any(re.fullmatch(pattern, text) for pattern in greeting_patterns)

def chat_with_bot(user_input: str, is_meditation: bool = False, token_limit: int = None, custom_system_prompt: str = None) -> str:
    text = user_input.lower().strip()

    if detect_suicidal_intent(text):
        print("⚠️ Suicidal intent detected — overriding model output.")
        return (
            "I'm really sorry you're feeling this way. You are not alone, and your life matters. "
            "You don’t have to go through this by yourself. Please consider speaking to a trained professional — "
            "support is available, and things can get better."
            + suicide_support_message
        )

    if is_greeting_or_name_query(text):
        return "Hi, I'm MAHI, your mental health support bot. I'm here to support you emotionally — feel free to share what's on your mind."

    banned_phrases = [
        "can i call you", "how old are you", "where are you from", "contact me",
        "email", "reach out to me", "what are you", "talk to me later",
        "can i message you", "are you a person"
    ]
    if any(phrase in text for phrase in banned_phrases):
        return "I'm just here to support you emotionally through this chat. I don't have a name or identity, but I'm here to help."

    # ✅ Prompts
    default_meditation_prompt = (
        "You are a meditation guide. Only output clean, short, step-by-step meditation instructions.\n"
        "Never include comments, emojis, tips, or rules. Each step should start with 'Step X: ...'."
    )
    default_chat_prompt = (
        "You are a calm and professional mental health assistant.\n"
        "You do NOT have a name, identity, background, or personal history.\n"
        "NEVER include personal names, dates, links, websites, emails, or phone numbers.\n"
        "Never say when or where you were created or trained.\n"
        "Do NOT suggest users can call or contact you — you only reply through this conversation.\n"
        "Your job is to provide emotional support only, not give medical advice or personal anecdotes.\n"
        "Do NOT use names like 'Sarah', 'Alex', 'Betsy', or 'Brianna'. Do not write replies like letters or notes.\n"
        "Be warm and empathetic, but strictly neutral and anonymous."
    )
    system_prompt = custom_system_prompt or (default_meditation_prompt if is_meditation else default_chat_prompt)
    max_tokens = token_limit or (600 if is_meditation else 250)
    temperature = 0.3 if is_meditation else 0.7

    # ✅ Contextual guidance (RAG)
    rag_context = ""
    if not is_meditation:
        snippet_data = get_similar_chat_snippet(user_input, return_score=True)
        if snippet_data:
            snippet, score = snippet_data
            if score >= 0.65:
                rag_context = f'\nUse this emotional support context if helpful:\n"""\n{snippet.strip()}\n"""\n'
                print(f"\n🧠 RAG Match Score: {score:.2f}\n📄 Snippet:\n{snippet.strip()}\n")
            else:
                rag_context = "\nRemember: You don’t have to face this alone. Your feelings are valid, even when others don’t understand them.\n"

    prompt = f"<|system|>\n{system_prompt}{rag_context}\n\n<|user|>\n{user_input.strip()}\n<|assistant|>\n"

    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("🧬 Full generated output:\n", full_output)

        response = full_output.split(prompt)[-1].strip() if prompt in full_output else full_output.split("<|assistant|>")[-1].strip()
        response = response.replace("<|user|>", "").replace("<|system|>", "").strip()
        response = clean_meditation_output(response) if is_meditation else clean_chat_output(response)

        if len(response.split()) < 10:
            response += " I'm here to talk whenever you're ready. Just take one step at a time."

        return response

    except Exception as e:
        print(f"❌ Generation error: {e}")
        return "I'm here for you. Let's try again gently." if is_meditation else "Something went wrong. Try again?"

# ✅ Output Cleaners
def clean_meditation_output(text: str) -> str:
    text = re.sub(r"(?i)[\u2600-\u26FF\U0001F300-\U0001FAD6].*", "", text)
    text = re.sub(r"(?i)(tip|rules):.*", "", text)
    text = re.sub(r"(Begin with|Start with|Let go of the need).*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"before (starting|beginning) Step\s?\d+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(Step\s?\d+:)", r"\n\1", text, flags=re.IGNORECASE)
    step_matches = re.findall(r"(Step\s?\d+:)", text, flags=re.IGNORECASE)
    if len(step_matches) <= 2:
        text = auto_segment_steps(text)
    return text.strip()

def auto_segment_steps(text: str) -> str:
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = [sentences[i:i+2] for i in range(0, len(sentences), 2)]
    return "\n".join([f"Step {i+1}: {' '.join(chunk)}" for i, chunk in enumerate(chunks)])

def clean_chat_output(text: str) -> str:
    text = re.sub(r"http[s]?://\S+", "", text)
    text = re.sub(r"1-800-\d{3}-\d{4}", "", text)
    text = re.sub(r"\b(988|741741)\b", "", text)
    text = re.sub(r"\b(my name is|this is|I am|I'm|They call me)\s+[A-Z][a-z]+\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(I am|I'm)\s+(a )?(therapist|counselor|doctor)[^.!?]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[-~*]*\b(lucifer|amy|alex|tina|jen)\b[-~*]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b~?[A-Z][a-z]+\s?:", "", text)
    text = re.sub(r"(~|--|—)?\s?(Love,|Sincerely,|Best,|Take care,|Regards,|Your friend,|Yours truly)[^.!?\"'\n]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(~|--|—)?\s?[A-Z][a-z]+\b\s*$", "", text)
    text = re.sub(r"my therapist (told me|said).*?(\\.|\n)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(call me|email me|reach out|contact me|text me|dm me|send me a message|talk to me directly|connect with me|we can chat|we can talk)\b[^.!?\"']*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^[A-Z][a-z]+:\s*", "", text)
    text = re.sub(r"[\(\[].*?(Sallie|Amy|GPT|Alex).*?[\)\]]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(:\)+|:\(+)+", "", text)
    text = re.sub(r"\*.*?\*", "", text)
    return text.strip()

# ✅ LLM-based personalized meditation
def generate_meditation_response(meditation_type: str, knowledge_context: str = None):
    try:
        docs = get_similar_meditation(meditation_type)
        if not docs:
            print("❌ No similar document found. Using fallback.")
            return chat_with_bot(
                user_input=f"Create a calm, step-by-step meditation for someone dealing with {meditation_type}.",
                is_meditation=True,
                token_limit=400
            )
        expert_script = docs[0].page_content
        prompt = f"""
Below is an expert meditation script.

Convert it into short, soothing meditation steps using the format:
Step 1: ...
Step 2: ...
Step 3: ...

{expert_script}

Begin with Step 1:
"""
        return chat_with_bot(
            user_input=prompt,
            is_meditation=True,
            token_limit=600
        )
    except Exception as e:
        print(f"❌ FAISS error: {e}")
        return chat_with_bot(
            user_input=f"Create a calm, step-by-step meditation for someone dealing with {meditation_type}.",
            is_meditation=True,
            token_limit=400
        )
