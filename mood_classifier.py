from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import datetime
import torch
import logging

# Set up logging
logger = logging.getLogger(__name__)

# Router for mood classification endpoints
router = APIRouter()

# Input schema for mood classification endpoint
class MoodClassificationRequest(BaseModel):
    user_id: str

# Define the 15 mood labels for classification
mood_labels = [
    "Depressed", "Sad", "Neutral", "Happy", "Excited",
    "Stressed", "Anxious", "Lonely", "Grateful",
    "Motivated", "Frustrated", "Overwhelmed", "Hopeful",
    "Confused", "Inspired"
]

# Helper function to fetch mood data from Firestore and filter by date range
def fetch_mood_data_from_firestore(user_id: str, start_date: str, end_date: str):
    from main import get_db
    
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Firebase not initialized")
    
    try:
        # Query Firestore for all mood logs of the user (without filtering by date yet)
        logs_ref = db.collection('mood_logs')
        query = logs_ref.where('userId', '==', user_id)
        results = query.stream()

        mood_logs = []
        for doc in results:
            mood_logs.append(doc.to_dict())

        # Convert the start_date and end_date to datetime objects
        start_date = datetime.datetime.strptime(start_date, "%Y-%m-%d")
        end_date = datetime.datetime.strptime(end_date, "%Y-%m-%d")

        # Filter logs by date range (start_date to end_date)
        filtered_logs = []
        for log in mood_logs:
            log_date = datetime.datetime.strptime(log['date'], "%Y-%m-%d")  # Convert log['date'] to datetime object
            if start_date <= log_date <= end_date:
                filtered_logs.append(log)

        return filtered_logs
    except Exception as e:
        logger.error(f"Error fetching mood data: {e}")
        raise HTTPException(status_code=500, detail=f"Error fetching mood data: {str(e)}")

# Function to use language model for mood classification through text generation
def classify_mood_with_generation(mood_text):
    """
    Use your language model to classify mood through text generation
    """
    from main import get_model, get_tokenizer
    
    model = get_model()
    tokenizer = get_tokenizer()
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    # Create a clear, structured prompt for mood classification
    prompt = f"""You are a mood classifier. Based on the following diary entries, classify the overall mood as exactly one of these words:
{', '.join(mood_labels)}

Diary entries: {mood_text[:1000]}

Classification:"""

    try:
        # Determine the device that the model is on
        device = next(model.parameters()).device

        # ✅ FIX: Remove padding from tokenizer call since we're not batching
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Generate response using your model
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=3,  # We only need one word
                temperature=0.1,   # Low temperature for more deterministic output
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        # Decode the generated text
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
        return classify_mood_with_simple_prompt(mood_text)
        
    except Exception as e:
        logger.error(f"Error in mood classification: {e}")
        raise HTTPException(status_code=500, detail=f"Error classifying mood: {str(e)}")

# Alternative prompt if first attempt doesn't work
def classify_mood_with_simple_prompt(mood_text):
    """
    Try a simpler prompt format
    """
    from main import get_model, get_tokenizer
    
    model = get_model()
    tokenizer = get_tokenizer()
    
    prompt = f"""Mood: {mood_text[:500]}

This person feels:"""

    try:
        device = next(model.parameters()).device
        # ✅ FIX: Remove padding from tokenizer call
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=2,
                temperature=0.05,  # Even lower temperature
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

        # Last resort: return Neutral if model doesn't generate a valid mood
        logger.warning("Model did not generate a valid mood classification. Returning 'Neutral'")
        return "Neutral"
        
    except Exception as e:
        logger.error(f"Error in simple mood classification: {e}")
        return "Neutral"

# Function to classify mood based on the last 30 days of mood logs
def classify_mood(mood_logs):
    # Combine notes from the mood logs into a single string
    mood_text = " ".join([log['note'] for log in mood_logs])
    
    # Use text generation for mood classification
    predicted_mood = classify_mood_with_generation(mood_text)
    return predicted_mood

# Mood classification endpoint
@router.post("/mood")
async def classify_mood_endpoint(request: MoodClassificationRequest):
    """
    Classify user's mood based on today's mood logs only
    """
    # Get today's date
    today = datetime.datetime.today()
    today_str = today.strftime('%Y-%m-%d')

    try:
        # Fetch the user's mood logs for today only from Firestore
        mood_logs = fetch_mood_data_from_firestore(request.user_id, today_str, today_str)

        if not mood_logs:
            raise HTTPException(status_code=404, detail="No mood logs found for this user today")

        # Classify the user's mood based on today's logs only
        predicted_mood = classify_mood(mood_logs)

        # Return the classified mood with additional info
        return {
            "predicted_mood": predicted_mood,
            "confidence": "high" if predicted_mood != "Neutral" else "medium",
            "logs_analyzed": len(mood_logs),
            "analysis_period": f"Today ({today_str})"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in mood classification endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred while classifying mood: {str(e)}")