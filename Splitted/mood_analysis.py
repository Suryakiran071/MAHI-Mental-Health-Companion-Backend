from fastapi import APIRouter, HTTPException
import torch
import datetime
from datetime import timedelta
import logging
from schemas import MoodAnalysisRequest, MoodAnalysisResponse

logger = logging.getLogger(__name__)
router = APIRouter()

def fetch_mood_data_from_firestore(user_id: str, start_date: str, end_date: str, db):
    """Fetch mood data from Firestore filtered by date range"""
    if db is None:
        raise ValueError("Firebase not initialized")
    
    try:
        logs_ref = db.collection('mood_logs')
        query = logs_ref.where('userId', '==', user_id)
        results = query.stream()

        mood_logs = []
        for doc in results:
            mood_logs.append(doc.to_dict())

        # Convert the start_date and end_date to datetime objects
        start_date_obj = datetime.datetime.strptime(start_date, "%Y-%m-%d")
        end_date_obj = datetime.datetime.strptime(end_date, "%Y-%m-%d")

        # Filter logs by date range
        filtered_logs = []
        for log in mood_logs:
            log_date = datetime.datetime.strptime(log['date'], "%Y-%m-%d")
            if start_date_obj <= log_date <= end_date_obj:
                filtered_logs.append(log)

        return filtered_logs
        
    except Exception as e:
        logger.error(f"Error fetching mood data: {e}")
        raise ValueError(f"Error fetching mood data: {str(e)}")

def analyze_mood_trends(mood_logs, model, tokenizer):
    """Generate mood analysis based on mood logs"""
    if model is None or tokenizer is None:
        raise ValueError("Models not loaded")
    
    # Create a summary of the mood logs
    mood_text = "\n".join([f"Date: {log['date']}, Mood: {log['mood']}, Note: {log['note']}" for log in mood_logs])

    prompt = f"""
    The user has provided their mood logs for the last few days. Based on this data, analyze the overall mood trends and provide the following:

    1. A general summary of the user's mood over the given period (e.g., predominantly positive, negative, or neutral).
    2. Identify any significant fluctuations or shifts in mood.
    3. Provide a concise suggestion to improve or maintain the user's well-being.

    Here is the user data:
    {mood_text}

    Output format:
    - Overall Mood Summary: [Summary of the user's mood trends]
    - Mood Fluctuations: [Details of significant mood shifts]
    - Suggestions: [One concise suggestion for the user]
    """

    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_length = inputs['input_ids'].shape[-1]
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=input_length + 300,
                num_return_sequences=1,
                temperature=0.7,
                top_p=0.9,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )

        generated_tokens = outputs[0][input_length:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Clean up the response
        response = response.strip()
        
        if response.startswith("Output format:"):
            lines = response.split('\n')
            start_idx = 0
            for i, line in enumerate(lines):
                if line.strip().startswith("- Overall Mood Summary:") and "Summary of the user's mood trends" not in line:
                    start_idx = i
                    break
            if start_idx > 0:
                response = '\n'.join(lines[start_idx:])
        
        return response.strip()
        
    except Exception as e:
        logger.error(f"Error in mood analysis: {e}")
        raise ValueError(f"Error analyzing mood: {str(e)}")

@router.post("/analyze_mood", response_model=MoodAnalysisResponse)
async def analyze_mood_endpoint(request: MoodAnalysisRequest):
    """Mood analysis endpoint to fetch data and perform analysis"""
    from main import model, tokenizer, db  # Import from main
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    # Get today's date and calculate the date 30 days ago
    today = datetime.datetime.today()
    start_date = today - timedelta(days=30)
    end_date = today

    start_date_str = start_date.strftime('%Y-%m-%d')
    end_date_str = end_date.strftime('%Y-%m-%d')

    try:
        # Fetch the user's mood logs for the last 30 days from Firestore
        mood_logs = fetch_mood_data_from_firestore(request.user_id, start_date_str, end_date_str, db)

        if not mood_logs:
            raise HTTPException(status_code=404, detail="No mood logs found for this user in the last 30 days")

        # Analyze the mood trends
        mood_analysis_report = analyze_mood_trends(mood_logs, model, tokenizer)

        return MoodAnalysisResponse(mood_analysis=mood_analysis_report)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in mood analysis endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred while analyzing mood: {str(e)}")
