from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional, Dict, Any
import datetime
import json
import re
import logging
import torch  # Add this import
from firebase_admin import firestore

# Set up logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter()

# Pydantic models for request/response
class ChatRequest(BaseModel):
    message: str
    mood: int = 5

class MoodRequest(BaseModel):
    mood: int

class FeedbackRequest(BaseModel):
    session_date: str
    score: int

class ChatResponse(BaseModel):
    success: bool
    response: str
    analysis: Dict[str, str]
    user_name: str
    session_date: str
    error: Optional[str] = None

class MoodResponse(BaseModel):
    success: bool
    welcome_message: str
    user_name: str
    mood_description: str
    error: Optional[str] = None

class ContextResponse(BaseModel):
    success: bool
    context: Dict[str, Any]
    error: Optional[str] = None

class FeedbackResponse(BaseModel):
    success: bool
    message: str
    error: Optional[str] = None

# Constants
USER_ID = "sBQxy7tCSATpgHW1y1tnR9aL2Xp1"  # You might want to make this dynamic

# Dependency to get database
def get_database():
    from main import get_db
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database not initialized")
    return db

# Dependency to get model and tokenizer
def get_model_components():
    from main import get_model, get_tokenizer
    model = get_model()
    tokenizer = get_tokenizer()
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    return model, tokenizer

# Helper functions
def get_user_context(db, user_id: str = USER_ID):
    """Get user context from Firestore"""
    try:
        user_doc = db.collection("cbtHistory").document(user_id)
        doc = user_doc.get()
        
        if not doc.exists:
            return {
                "user_name": "Friend",
                "last_thought": None,
                "last_reframe": None,
                "prev_mood": None,
                "current_mood": None,
                "is_first_session": True
            }

        data = doc.to_dict()
        history = data.get("cbt_history", [])
        mood_log = data.get("mood_log", [])

        if len(history) == 0 or len(mood_log) < 2:
            return {
                "user_name": data.get("name", "Friend"),
                "last_thought": None,
                "last_reframe": None,
                "prev_mood": None,
                "current_mood": None,
                "is_first_session": True
            }

        last_thought = history[-1]["thought"]
        last_reframe = history[-1]["reframe"]
        prev_mood = mood_log[-2]["rating"]
        current_mood = mood_log[-1]["rating"]

        return {
            "user_name": data.get("name", "Friend"),
            "last_thought": last_thought,
            "last_reframe": last_reframe,
            "prev_mood": prev_mood,
            "current_mood": current_mood,
            "is_first_session": False
        }
    except Exception as e:
        logger.error(f"Error getting user context: {e}")
        return {
            "user_name": "Friend",
            "last_thought": None,
            "last_reframe": None,
            "prev_mood": None,
            "current_mood": None,
            "is_first_session": True
        }

def generate_cbt_response_with_local_model(model, tokenizer, user_name: str, user_input: str, mood_rating: int):
    """Generate CBT response using local Llama model"""
    try:
        mood_description = (
            "very low" if mood_rating <= 3 else
            "a bit low" if mood_rating <= 5 else
            "moderate" if mood_rating <= 7 else
            "pretty good" if mood_rating <= 9 else
            "excellent"
        )

        prompt = f"""You are MAHI (Mental Health AI), a compassionate CBT therapist.

You are having a personal session with {user_name}, who is currently feeling {mood_description} (mood rating: {mood_rating}/10).

User said: "{user_input}"

Your job:
1. Personally greet {user_name} with empathy.
2. Reflect on their emotional state.
3. Gently identify any unhelpful thinking patterns or distortions.
4. Use CBT methods to help reframe the thought constructively.
5. End with a calming or motivational quote, tip, or affirmation.
6. Sign off with: "You've got this, {user_name}. - MAHI 💙"

Keep the tone warm, encouraging, and human—not robotic.

Response:"""

        # Tokenize the prompt
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode the response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the generated part (remove the prompt)
        response = response[len(prompt):].strip()
        
        return response

    except Exception as e:
        logger.error(f"Error generating CBT response: {e}")
        return f"I'm here to help you, {user_name}. Sometimes I have trouble processing, but I want you to know that your feelings are valid and we can work through this together. You've got this, {user_name}. - MAHI 💙"

def extract_distortion_and_reframe_local(model, tokenizer, user_input: str):
    """Extract cognitive distortion and reframe using local model"""
    try:
        prompt = f"""Analyze this thought for cognitive distortions and provide a CBT reframe:

User thought: "{user_input}"

Identify the cognitive distortion (if any) and provide a helpful reframe. 
Common distortions include: all-or-nothing thinking, catastrophizing, mind reading, fortune telling, emotional reasoning, should statements, labeling, personalization, mental filtering, overgeneralization.

Format your response as:
Distortion: [name of distortion or "None identified"]
Reframe: [helpful CBT reframe]

Response:"""

        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response[len(prompt):].strip()
        
        # Parse the response to extract distortion and reframe
        distortion_match = re.search(r'Distortion:\s*(.+)', response)
        reframe_match = re.search(r'Reframe:\s*(.+)', response)
        
        distortion = distortion_match.group(1).strip() if distortion_match else "Unknown"
        reframe = reframe_match.group(1).strip() if reframe_match else "Let's try to look at this situation from a different perspective."
        
        return {
            "distortion": distortion,
            "reframe": reframe
        }
        
    except Exception as e:
        logger.error(f"Error extracting distortion and reframe: {e}")
        return {
            "distortion": "Unknown",
            "reframe": "Let's try to look at this situation from a different perspective."
        }

def save_cbt_session(db, user_input: str, reframe: str, distortion: str, mood_rating: int, user_id: str = USER_ID):
    """Save CBT session to Firestore"""
    try:
        now = datetime.datetime.now()
        timestamp = now.isoformat()
        date = now.date().isoformat()

        session_data = {
            "date": timestamp,
            "mood": mood_rating,
            "thought": user_input,
            "distortion": distortion,
            "reframe": reframe,
            "response_score": 0
        }

        mood_data = {
            "date": date,
            "rating": mood_rating
        }

        user_doc = db.collection("cbtHistory").document(user_id)
        user_doc.update({
            "cbt_history": firestore.ArrayUnion([session_data]),
            "mood_log": firestore.ArrayUnion([mood_data]),
            "last_session": timestamp,
            "total_sessions": firestore.Increment(1),
            "updated_at": timestamp
        })
        
        return True
    except Exception as e:
        logger.error(f"Error saving CBT session: {e}")
        return False

# API Routes
@router.get("/context", response_model=ContextResponse)
async def get_context_endpoint(db=Depends(get_database)):
    """Get user context"""
    try:
        context = get_user_context(db)
        return ContextResponse(success=True, context=context)
    except Exception as e:
        logger.error(f"Error in get_context_endpoint: {e}")
        return ContextResponse(success=False, context={}, error=str(e))

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    db=Depends(get_database),
    model_components=Depends(get_model_components)
):
    """Main chat endpoint for CBT interaction"""
    try:
        model, tokenizer = model_components
        
        if not request.message:
            raise HTTPException(status_code=400, detail="Message is required")
        
        if not (1 <= request.mood <= 10):
            raise HTTPException(status_code=400, detail="Mood rating must be between 1 and 10")

        # Get user context
        context = get_user_context(db)
        user_name = context['user_name']

        # Generate full CBT response
        full_response = generate_cbt_response_with_local_model(
            model, tokenizer, user_name, request.message, request.mood
        )

        # Extract distortion and reframe
        analysis = extract_distortion_and_reframe_local(model, tokenizer, request.message)

        # Save session
        session_date = datetime.datetime.now().isoformat()
        save_success = save_cbt_session(
            db, request.message, analysis["reframe"], analysis["distortion"], request.mood
        )

        if not save_success:
            logger.warning("Failed to save CBT session to database")

        return ChatResponse(
            success=True,
            response=full_response,
            analysis=analysis,
            user_name=user_name,
            session_date=session_date
        )

    except Exception as e:
        logger.error(f"Error in chat_endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/mood", response_model=MoodResponse)
async def submit_mood_endpoint(
    request: MoodRequest,
    db=Depends(get_database)
):
    """Submit mood rating and get welcome message"""
    try:
        if not (1 <= request.mood <= 10):
            raise HTTPException(status_code=400, detail="Mood rating must be between 1 and 10")

        context = get_user_context(db)
        user_name = context['user_name']

        mood_description = (
            "very low" if request.mood <= 3 else
            "a bit low" if request.mood <= 5 else
            "moderate" if request.mood <= 7 else
            "pretty good" if request.mood <= 9 else
            "excellent"
        )

        welcome_message = f"Hello {user_name}! I can see you're feeling {mood_description.lower()} today ({request.mood}/10). I'm here to listen and help you work through whatever is on your mind. What would you like to talk about?"

        return MoodResponse(
            success=True,
            welcome_message=welcome_message,
            user_name=user_name,
            mood_description=mood_description
        )

    except Exception as e:
        logger.error(f"Error in submit_mood_endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback_endpoint(
    request: FeedbackRequest,
    db=Depends(get_database)
):
    """Submit feedback for a CBT session"""
    try:
        if not (1 <= request.score <= 5):
            raise HTTPException(status_code=400, detail="Score must be between 1 and 5")

        user_doc = db.collection("cbtHistory").document(USER_ID)
        doc = user_doc.get()
        
        if not doc.exists:
            raise HTTPException(status_code=404, detail="User history not found")

        data = doc.to_dict()
        history = data.get("cbt_history", [])
        
        # Find and update the matching session
        updated = False
        for entry in history:
            if entry.get("date") == request.session_date:
                entry["response_score"] = request.score
                updated = True
                break

        if not updated:
            raise HTTPException(status_code=404, detail="Matching session not found")

        # Update the document
        user_doc.update({"cbt_history": history})

        return FeedbackResponse(
            success=True,
            message="Feedback recorded successfully."
        )

    except Exception as e:
        logger.error(f"Error in submit_feedback_endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def cbt_health_check():
    """Health check for CBT module"""
    return {
        "status": "healthy",
        "module": "CBT Chatbot",
        "timestamp": datetime.datetime.now().isoformat()
    }