from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import datetime
from datetime import timedelta
import torch
import logging
import re

# Set up logging
logger = logging.getLogger(__name__)

# Router for mood analysis endpoints
router = APIRouter()

# Input schema for mood analysis endpoint
class MoodAnalysisRequest(BaseModel):
    user_id: str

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

# Function to generate mood analysis based on the overall data
def analyze_mood_trends(mood_logs):
    from main import get_model, get_tokenizer
    
    model = get_model()
    tokenizer = get_tokenizer()
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    # Sort mood logs by date for chronological analysis
    sorted_logs = sorted(mood_logs, key=lambda x: x['date'])
    
    # Create a more structured summary of the mood logs
    mood_summary = []
    for log in sorted_logs:
        mood_summary.append(f"Date: {log['date']}, Mood: {log['mood']}, Note: {log['note']}")
    
    mood_text = "\n".join(mood_summary)
    
    # Count mood frequencies for context
    mood_counts = {}
    for log in mood_logs:
        mood = log['mood']
        mood_counts[mood] = mood_counts.get(mood, 0) + 1
    
    mood_distribution = ", ".join([f"{mood}: {count}" for mood, count in mood_counts.items()])

    # Improved prompt with clearer structure and examples
    prompt = f"""Based on the user's mood logs over the past month, provide a comprehensive mood analysis.

User's Mood Data:
{mood_text}

Mood Distribution: {mood_distribution}

Please provide a detailed analysis with exactly these sections:

Overall Mood Summary: [Analyze the dominant mood patterns and overall emotional state]

Mood Fluctuations: [Identify specific patterns, improvements, or concerning trends]

Suggestions: [Provide 2-3 specific, actionable recommendations for well-being]

Analysis:

Overall Mood Summary:"""

    try:
        # Determine the device that the model is on
        device = next(model.parameters()).device
        
        # Tokenize the input with proper truncation
        inputs = tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=1024  # Ensure we don't exceed model limits
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Get the input length to extract only generated tokens later
        input_length = inputs['input_ids'].shape[-1]
        logger.info(f"Input length: {input_length} tokens")

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=500,  # Increased for more comprehensive analysis
                num_return_sequences=1,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,  # Enable sampling for more varied responses
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,  # Prevent repetition of 3-grams
            )

        # Extract only the generated part (exclude the input prompt)
        generated_tokens = outputs[0][input_length:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Clean up the response
        response = response.strip()
        
        # Post-process to ensure proper formatting
        response = post_process_mood_analysis(response, mood_counts)
        
        return response
        
    except Exception as e:
        logger.error(f"Error in mood analysis: {e}")
        # Provide a fallback analysis based on the data
        return generate_fallback_analysis(mood_logs, mood_counts)

def post_process_mood_analysis(response, mood_counts):
    """
    Post-process the mood analysis to ensure proper formatting and completeness
    """
    # If response is too short or doesn't contain expected sections, enhance it
    if len(response) < 200 or not any(section in response for section in ["Overall Mood Summary", "Mood Fluctuations", "Suggestions"]):
        return generate_structured_analysis(mood_counts, response)
    
    # Clean up any formatting issues
    response = response.replace("Analysis:", "").strip()
    
    # Ensure proper section headers
    response = re.sub(r"Overall Mood Summary:?\s*", "Overall Mood Summary: ", response)
    response = re.sub(r"Mood Fluctuations:?\s*", "\n\nMood Fluctuations: ", response)
    response = re.sub(r"Suggestions:?\s*", "\n\nSuggestions: ", response)
    
    return response

def generate_structured_analysis(mood_counts, partial_response=""):
    """
    Generate a structured analysis when the model output is insufficient
    """
    total_logs = sum(mood_counts.values())
    dominant_mood = max(mood_counts.items(), key=lambda x: x[1])
    
    # Calculate percentages
    mood_percentages = {mood: (count/total_logs)*100 for mood, count in mood_counts.items()}
    
    analysis = f"""Overall Mood Summary: Based on {total_logs} mood entries, your emotional state shows {dominant_mood[0]} as the dominant mood ({dominant_mood[1]} entries, {mood_percentages[dominant_mood[0]]:.1f}%). """
    
    if "Very Sad" in mood_counts or "Sad" in mood_counts:
        sad_count = mood_counts.get("Very Sad", 0) + mood_counts.get("Sad", 0)
        analysis += f"There are significant signs of sadness and distress ({sad_count} entries combined). "
    
    if "Happy" in mood_counts or "Neutral" in mood_counts:
        positive_count = mood_counts.get("Happy", 0) + mood_counts.get("Neutral", 0)
        analysis += f"However, there are also {positive_count} entries showing neutral to positive states, indicating resilience. "
    
    analysis += "\n\nMood Fluctuations: "
    
    # Analyze patterns
    if mood_counts.get("Very Sad", 0) > mood_counts.get("Sad", 0):
        analysis += "The data shows periods of intense emotional distress, particularly around relationship difficulties. "
    
    if mood_counts.get("Happy", 0) > 0:
        analysis += "There are encouraging signs of emotional recovery and positive moments, especially in recent entries. "
    
    if mood_counts.get("Neutral", 0) > 0:
        analysis += "The presence of neutral moods suggests emotional stabilization and healing progress. "
    
    analysis += "\n\nSuggestions: "
    
    # Provide tailored suggestions based on mood patterns
    if mood_counts.get("Very Sad", 0) + mood_counts.get("Sad", 0) > total_logs * 0.5:
        analysis += "1. Consider seeking support from a mental health professional to help process these difficult emotions. "
        analysis += "2. Establish daily self-care routines including gentle exercise, proper nutrition, and adequate sleep. "
        analysis += "3. Connect with supportive friends and family members who can provide emotional comfort during this challenging time."
    else:
        analysis += "1. Continue building on the positive momentum shown in recent entries. "
        analysis += "2. Maintain healthy coping strategies that have been helping you heal. "
        analysis += "3. Consider journaling or mindfulness practices to support continued emotional growth."
    
    return analysis

def generate_fallback_analysis(mood_logs, mood_counts):
    """
    Generate a fallback analysis when the model fails completely
    """
    logger.warning("Using fallback mood analysis due to model error")
    return generate_structured_analysis(mood_counts)

# Mood analysis endpoint to fetch data and perform analysis
@router.post("/analyze")
async def analyze_mood(request: MoodAnalysisRequest):
    # Get today's date and calculate the date 30 days ago
    today = datetime.datetime.today()
    start_date = today - datetime.timedelta(days=30)  # Subtract 30 days from today
    end_date = today  # Today's date as the last day

    # Format the dates to strings (YYYY-MM-DD) for querying Firestore
    start_date_str = start_date.strftime('%Y-%m-%d')
    end_date_str = end_date.strftime('%Y-%m-%d')

    try:
        # Fetch the user's mood logs for the last 30 days from Firestore
        mood_logs = fetch_mood_data_from_firestore(request.user_id, start_date_str, end_date_str)

        if not mood_logs:
            raise HTTPException(status_code=404, detail="No mood logs found for this user in the last 30 days")

        # Analyze the mood trends
        mood_analysis_report = analyze_mood_trends(mood_logs)

        # Return the analysis report as response
        print(mood_logs)
        return {"mood_analysis": mood_analysis_report}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in mood analysis endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred while analyzing mood: {str(e)}")