from fastapi import APIRouter, HTTPException
import torch
import datetime
import logging
from schemas import MoodClassificationRequest, MoodClassificationResponse

logger = logging.getLogger(__name__)
router = APIRouter()

# Define the 15 mood labels for classification
mood_labels = [
    "Depressed", "Sad", "Neutral", "Happy", "Excited",
    "Stressed", "Anxious", "Lonely", "Grateful",
    "Motivated", "Frustrated", "Overwhelmed", "Hopeful",
    "Confused", "Inspired"
]

def classify_mood_with_generation(mood_text, model, tokenizer):
    """Classify mood using text generation"""
    if model is None or tokenizer is None:
        raise ValueError("Models not loaded")
    
    prompt = f"""You are a mood classifier. Based on the following diary entries, classify the overall mood as exactly one of these words:
{', '.join(mood_labels)}

Diary entries: {mood_text[:1000]}

Classification:"""

    try:
        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=3,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = generated_text[len(prompt):].strip()

        logger.info(f"Model generated: '{response}'")

        # Extract mood from response - look for exact matches first
        response_words = response.split()
        for word in response_words:
            word_clean = word.strip('.,!?').title()
            if word_clean in mood_labels:
                return word_clean

        # If no exact match, try fuzzy matching
        response_lower = response.lower()
        for mood in mood_labels:
            if mood.lower() in response_lower:
                return mood

        # If still no match, try the first few characters
        for mood in mood_labels:
            if len(response) >= 3 and mood.lower().startswith(response_lower[:3]):
                return mood

        # If your model doesn't generate a valid mood, try with a different prompt
        return classify_mood_with_simple_prompt(mood_text, model, tokenizer)
        
    except Exception as e:
        logger.error(f"Error in mood classification: {e}")
        raise ValueError(f"Error classifying mood: {str(e)}")

def classify_mood_with_simple_prompt(mood_text, model, tokenizer):
    """Alternative simple prompt for mood classification"""
    prompt = f"""Mood: {mood_text[:500]}

This person feels:"""

    try:
        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=2,
                temperature=0.05,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = generated_text[len(prompt):].strip()

        logger.info(f"Simple prompt generated: '{response}'")

        # Look for mood in response
        for mood in mood_labels:
            if mood.lower() in response.lower():
                return mood

        # Last resort: return Neutral
        logger.warning("Model did not generate a valid mood classification. Returning 'Neutral'")
        return "Neutral"
        
    except Exception as e:
        logger.error(f"Error in simple mood classification: {e}")
        return "Neutral"

def classify_mood(mood_logs, model, tokenizer):
    """Classify mood based on mood logs"""
    mood_text = " ".join([log['note'] for log in mood_logs])
    predicted_mood = classify_mood_with_generation(mood_text, model, tokenizer)
    return predicted_mood

@router.post("/classify_mood", response_model=MoodClassificationResponse)
async def classify_mood_endpoint(request: MoodClassificationRequest):
    """Classify user's mood based on today's mood logs only"""
    from main import model, tokenizer, db  # Import from main
    from mood_analysis import fetch_mood_data_from_firestore  # Import helper function
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    # Get today's date
    today = datetime.datetime.today()
    today_str = today.strftime('%Y-%m-%d')

    try:
        # Fetch the user's mood logs for today only from Firestore
        mood_logs = fetch_mood_data_from_firestore(request.user_id, today_str, today_str, db)

        if not mood_logs:
            raise HTTPException(status_code=404, detail="No mood logs found for this user today")

        # Classify the user's mood based on today's logs only
        predicted_mood = classify_mood(mood_logs, model, tokenizer)

        return MoodClassificationResponse(
            predicted_mood=predicted_mood,
            confidence="high" if predicted_mood != "Neutral" else "medium",
            logs_analyzed=len(mood_logs),
            analysis_period=f"Today ({today_str})"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in mood classification endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred while classifying mood: {str(e)}")
