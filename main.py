from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os
from cbt_chatbot import router as cbt_router


# Firebase Admin SDK Initialization
import firebase_admin
from firebase_admin import credentials, firestore

# Import route modules
from chatbot import router as chatbot_router
from mood_analysis import router as mood_router
from mood_classifier import router as classifier_router
from meditation import router as meditation_router

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model components
tokenizer = None
model = None
db = None

# ✅ Paths to the local models
base_model_path = r"D:\VS Code\LLM Project\Backend\llama3-base-model"
adapter_path = r"D:\VS Code\LLM Project\Backend\llama3-chatbot-peft"

# Firebase initialization
def initialize_firebase():
    global db
    try:
        cred = credentials.Certificate(r"D:\VS Code\LLM Project\Backend\mahi-82b54-firebase-adminsdk-fbsvc-56205a9849.json")
        firebase_admin.initialize_app(cred)
        db = firestore.client()
        logger.info("Firebase initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Firebase initialization failed: {e}")
        db = None
        return False

# Model loading function with error handling
def load_models():
    global tokenizer, model
    
    try:
        # Check if paths exist
        if not os.path.exists(base_model_path):
            logger.error(f"Base model path does not exist: {base_model_path}")
            return False
        
        if not os.path.exists(adapter_path):
            logger.error(f"Adapter path does not exist: {adapter_path}")
            return False
        
        logger.info("Starting model loading...")
        
        # Load tokenizer
        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        
        # ✅ FIX: Set padding token if not already set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info("Set pad_token to eos_token")
        
        logger.info("Tokenizer loaded successfully")
        
        # Load base model with better device handling
        logger.info("Loading base model...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        # Load with lower precision to save memory
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path, 
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            low_cpu_mem_usage=True
        )
        logger.info("Base model loaded successfully")
        
        # Load PEFT adapter
        logger.info("Loading PEFT adapter...")
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model.eval()  # Set to inference mode
        logger.info("PEFT adapter loaded successfully")
        
        logger.info("All models loaded successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        return False

# FastAPI app setup
app = FastAPI()

# Allow cross-origin requests (CORS) for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or ["http://localhost:5173"] for Vite dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models and Firebase on startup
@app.on_event("startup")
async def startup_event():
    logger.info("Starting application...")
    
    # Initialize Firebase
    firebase_success = initialize_firebase()
    
    # Load models
    model_success = load_models()
    
    if not model_success:
        logger.error("Failed to load models. Some endpoints may not work.")
    
    if not firebase_success:
        logger.error("Failed to initialize Firebase. Database operations may not work.")

# Health check endpoint
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": model is not None,
        "firebase_connected": db is not None
    }

# Include routers
app.include_router(chatbot_router, prefix="/chatbot", tags=["chatbot"])
app.include_router(mood_router, prefix="/mood", tags=["mood-analysis"])
app.include_router(classifier_router, prefix="/classify", tags=["mood-classification"])
app.include_router(meditation_router, prefix="/meditation", tags=["meditation"])
app.include_router(cbt_router, prefix="/cbt", tags=["cbt-chatbot"])

# Getter functions for shared resources
def get_model():
    return model

def get_tokenizer():
    return tokenizer

def get_db():
    return db

# Run the FastAPI app with Uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)