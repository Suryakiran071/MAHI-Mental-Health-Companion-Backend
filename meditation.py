from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
import torch
import logging
import re

# Set up logging
logger = logging.getLogger(__name__)

# Router for meditation endpoints
router = APIRouter()

# Import meditation-related functions
try:
    from vector_retriever import get_similar_meditation
    logger.info("Successfully imported vector_retriever")
except ImportError as e:
    logger.warning(f"Could not import vector_retriever: {e}")
    get_similar_meditation = None

# Meditation generation function using your existing model
def generate_meditation_response(meditation_type: str, knowledge_context: str = None):
    """
    Generate personalized meditation using your existing model with optional RAG context
    """
    from main import get_model, get_tokenizer
    
    model = get_model()
    tokenizer = get_tokenizer()
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    try:
        # Try to use RAG if available
        rag_context = ""
        if get_similar_meditation:
            try:
                docs = get_similar_meditation(meditation_type)
                if docs:
                    expert_script = docs[0].page_content
                    rag_context = f"\n\nUse this expert meditation guidance as reference:\n{expert_script[:800]}"
                    logger.info(f"Using RAG context for meditation: {meditation_type}")
            except Exception as e:
                logger.warning(f"RAG retrieval failed, using fallback: {e}")
        
        # Create meditation prompt
        prompt = f"""You are a meditation guide. Create a calm, step-by-step meditation for someone dealing with {meditation_type}.

Requirements:
- Provide clear, numbered steps (Step 1, Step 2, etc.)
- Keep each step simple and soothing
- Focus on breathing, mindfulness, and relaxation
- Make it 5-8 steps total
- Be gentle and supportive in tone{rag_context}

Create a meditation for: {meditation_type}

Step 1:"""

        # Generate meditation
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        input_length = inputs['input_ids'].shape[-1]
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=input_length + 400,  # Allow for longer meditation
                temperature=0.3,  # Lower temperature for more focused meditation
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        # Extract generated part
        generated_tokens = outputs[0][input_length:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Clean and format the meditation
        response = clean_meditation_output(response)
        
        return response.strip()
        
    except Exception as e:
        logger.error(f"Error generating meditation: {e}")
        # Fallback meditation
        return generate_fallback_meditation(meditation_type)

def clean_meditation_output(text: str) -> str:
    """
    Clean and format meditation output
    """
    # Remove emojis and tips
    text = re.sub(r"(?i)[\u2600-\u26FF\U0001F300-\U0001FAD6].*", "", text)
    text = re.sub(r"(?i)(tip|rules|note):.*", "", text)
    
    # Format steps properly
    text = re.sub(r"(Step\s?\d+:)", r"\n\1", text, flags=re.IGNORECASE)
    
    # Auto-segment if not enough steps
    step_matches = re.findall(r"(Step\s?\d+:)", text, flags=re.IGNORECASE)
    if len(step_matches) <= 2:
        text = auto_segment_steps(text)
    
    return text.strip()

def auto_segment_steps(text: str) -> str:
    """
    Auto-segment text into meditation steps
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = [sentences[i:i+2] for i in range(0, len(sentences), 2)]
    return "\n".join([f"Step {i+1}: {' '.join(chunk)}" for i, chunk in enumerate(chunks) if chunk])

def generate_fallback_meditation(meditation_type: str) -> str:
    """
    Fallback meditation when model fails
    """
    return f"""Step 1: Find a comfortable position and close your eyes gently.

Step 2: Take three deep breaths, inhaling slowly through your nose and exhaling through your mouth.

Step 3: Focus on your breath as it naturally flows in and out, without trying to change it.

Step 4: When thoughts about {meditation_type} arise, acknowledge them kindly and return your attention to your breath.

Step 5: Feel your body relaxing with each exhale, releasing any tension or worry.

Step 6: Rest in this peaceful state for a few more moments, knowing that you are safe and supported.

Step 7: When ready, slowly open your eyes and carry this sense of calm with you."""

# ============================================
# MEDITATION ENDPOINTS
# ============================================

@router.get("/dynamic/")
async def get_dynamic_meditation(
    issue: str = Query(..., description="Type of meditation issue (e.g., anxiety, stress, sleep)"),
    use_llm: bool = Query(True, description="Whether to use LLM generation")
):
    """
    Generate dynamic meditation based on user's issue
    """
    logger.info(f"🧘 Dynamic Meditation requested for: {issue}")
    
    if not use_llm:
        return {
            "issue": issue,
            "title": f"{issue.title()} Meditation",
            "script": "Please enable LLM generation for personalized meditation.",
            "tags": [issue],
            "duration": None,
            "source": "none",
            "knowledge_used": False
        }
    
    try:
        # Generate meditation using your model
        script = generate_meditation_response(issue)
        
        return {
            "issue": issue,
            "title": f"AI-Personalized {issue.title()} Meditation",
            "script": script,
            "tags": [issue, "AI-Generated", "Personalized"],
            "duration": "10-15 minutes",
            "source": "llm_generated",
            "knowledge_used": get_similar_meditation is not None
        }
        
    except Exception as e:
        logger.error(f"Error generating meditation: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating meditation: {str(e)}")

@router.get("/test_retriever")
async def test_retrieval(q: str = Query(..., description="Query to test retrieval")):
    """
    Test vector retrieval functionality (optional debug endpoint)
    """
    if not get_similar_meditation:
        return {"error": "Vector retrieval not available", "matches": []}
    
    try:
        docs = get_similar_meditation(q)
        return {"matches": [d.metadata for d in docs] if docs else []}
    except Exception as e:
        logger.error(f"Error in test retrieval: {e}")
        return {"error": str(e), "matches": []}