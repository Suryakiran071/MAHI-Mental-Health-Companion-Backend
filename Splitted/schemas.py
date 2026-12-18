from pydantic import BaseModel

class ChatRequest(BaseModel):
    user_input: str

class MoodAnalysisRequest(BaseModel):
    user_id: str

class MoodClassificationRequest(BaseModel):
    user_id: str

class ChatResponse(BaseModel):
    response: str

class MoodAnalysisResponse(BaseModel):
    mood_analysis: str

class MoodClassificationResponse(BaseModel):
    predicted_mood: str
    confidence: str
    logs_analyzed: int
    analysis_period: str

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    firebase_connected: bool