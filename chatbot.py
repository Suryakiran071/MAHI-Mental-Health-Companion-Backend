from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import torch
import logging
import re

# Set up logging
logger = logging.getLogger(__name__)

# Router for chatbot endpoints
router = APIRouter()

# Input schema for chat endpoint
class ChatRequest(BaseModel):
    user_input: str

# ✅ Suicide support message from old inference
suicide_support_message = (
    "If you're feeling overwhelmed, please consider talking to someone you trust or a trained professional.\n\n"
    "🔍 You can find confidential support at:\n"
    "🔗 Find a Helpline (India): https://findahelpline.com/countries/in/topics/suicidal-thoughts\n"
    "🔗 AASRA Suicide Prevention: https://www.aasra.info/contact.html"
)

# ✅ Suicidal intent patterns from old inference
suicide_patterns = [
    r"kill myself", r"want to die", r"end my life", r"commit suicide",
    r"hurting myself", r"thinking of suicide", r"jump off", r"overdose",
    r"suicidal thoughts", r"i'm suicidal", r"can't go on", r"not worth living",
    r"cut myself", r"i wanna die", r"i want to die", r"bridge.*only way",
    r"i give up", r"no one will miss me", r"life is pointless",
    r"i hate living", r"nothing matters", r"ending it all"
]

def detect_suicidal_intent(user_input: str) -> bool:
    """
    Detect if user input contains suicidal intent patterns
    """
    text = user_input.lower()
    return any(re.search(p, text) for p in suicide_patterns)

def is_greeting_or_name_query(text: str) -> bool:
    """
    Check if the input is a greeting or name query
    """
    text = text.lower().strip()
    common_phrases = [
        "who are you", "what's your name", "who is this", "your name", 
        "are you a bot", "are you real"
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

def clean_chat_output(text: str) -> str:
    """
    Clean the chat output to remove unwanted patterns
    """
    # Remove URLs and phone numbers
    text = re.sub(r"http[s]?://\S+", "", text)
    text = re.sub(r"1-800-\d{3}-\d{4}", "", text)
    text = re.sub(r"\b(988|741741)\b", "", text)
    
    # Remove personal identifiers
    text = re.sub(r"\b(my name is|this is|I am|I'm|They call me)\s+[A-Z][a-z]+\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(I am|I'm)\s+(a )?(therapist|counselor|doctor)[^.!?]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[-~*]*\b(lucifer|amy|alex|tina|jen)\b[-~*]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b~?[A-Z][a-z]+\s?:", "", text)
    
    # Remove sign-offs
    text = re.sub(r"(~|--|—)?\s?(Love,|Sincerely,|Best,|Take care,|Regards,|Your friend,|Yours truly)[^.!?\"'\n]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(~|--|—)?\s?[A-Z][a-z]+\b\s*$", "", text)
    
    # Remove contact suggestions
    text = re.sub(r"\b(call me|email me|reach out|contact me|text me|dm me|send me a message|talk to me directly|connect with me|we can chat|we can talk)\b[^.!?\"']*", "", text, flags=re.IGNORECASE)
    
    # Remove misc patterns
    text = re.sub(r"^[A-Z][a-z]+:\s*", "", text)
    text = re.sub(r"[\(\[].*?(Sallie|Amy|GPT|Alex).*?[\)\]]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(:\)+|:\(+)+", "", text)
    text = re.sub(r"\*.*?\*", "", text)
    
    return text.strip()

def generate_chat_response(user_input: str, model, tokenizer) -> str:
    """
    Generate chat response using the model with proper safeguards
    """
    try:
        # System prompt for mental health support
        system_prompt = (
            "You are a calm and professional mental health assistant called MAHI.\n"
            "You do NOT have a name, identity, background, or personal history.\n"
            "NEVER include personal names, dates, links, websites, emails, or phone numbers.\n"
            "Never say when or where you were created or trained.\n"
            "Do NOT suggest users can call or contact you — you only reply through this conversation.\n"
            "Your job is to provide emotional support only, not give medical advice or personal anecdotes.\n"
            "Do NOT use names like 'Sarah', 'Alex', 'Betsy', or 'Brianna'. Do not write replies like letters or notes.\n"
            "Be warm and empathetic, but strictly neutral and anonymous.\n"
            "Keep responses concise and supportive."
        )
        
        # Create conversation format
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input.strip()}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=250,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        generated_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
        response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Clean the response
        response_text = clean_chat_output(response_text)
        
        # Ensure minimum response length
        if len(response_text.split()) < 10:
            response_text += " I'm here to talk whenever you're ready. Just take one step at a time."
        
        return response_text
        
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return "I'm here for you. Let's try again - what's on your mind?"

# Chat endpoint to handle conversation
@router.post("/chat")
async def chat(request: ChatRequest):
    # Import here to avoid circular imports
    from main import get_model, get_tokenizer
    
    model = get_model()
    tokenizer = get_tokenizer()
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    try:
        user_input = request.user_input.strip()
        text = user_input.lower()
        
        # ✅ Priority 1: Check for suicidal intent
        if detect_suicidal_intent(text):
            logger.warning("⚠️ Suicidal intent detected — overriding model output.")
            response = (
                "I'm really sorry you're feeling this way. You are not alone, and your life matters. "
                "You don't have to go through this by yourself. Please consider speaking to a trained professional — "
                "support is available, and things can get better."
                + suicide_support_message
            )
            return {"response": response, "suicide_detected": True}
        
        # ✅ Priority 2: Handle greetings and name queries
        if is_greeting_or_name_query(text):
            response = "Hi, I'm MAHI, your mental health support bot. I'm here to support you emotionally — feel free to share what's on your mind."
            return {"response": response, "greeting": True}
        
        # ✅ Priority 3: Handle banned phrases
        banned_phrases = [
            "can i call you", "how old are you", "where are you from", "contact me",
            "email", "reach out to me", "what are you", "talk to me later",
            "can i message you", "are you a person"
        ]
        if any(phrase in text for phrase in banned_phrases):
            response = "I'm just here to support you emotionally through this chat. I don't have a name or identity, but I'm here to help."
            return {"response": response, "banned_query": True}
        
        # ✅ Priority 4: Generate normal response
        response = generate_chat_response(user_input, model, tokenizer)
        
        return {"response": response}
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

# Health check for chatbot
@router.get("/health")
async def chatbot_health():
    from main import get_model, get_tokenizer
    
    model = get_model()
    tokenizer = get_tokenizer()
    
    return {
        "status": "healthy" if model and tokenizer else "unhealthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None
    }