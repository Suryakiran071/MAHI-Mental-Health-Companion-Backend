from fastapi import APIRouter, HTTPException
import torch
import logging
from schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter()

def process_chat(user_input: str, model, tokenizer):
    """Process chat input and return response"""
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_input}],
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=100, 
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1
            )

        generated_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
        response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return response_text.strip()
        
    except Exception as e:
        logger.error(f"Error in chat processing: {e}")
        raise ValueError(f"Error processing chat: {str(e)}")

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint to handle conversation"""
    from main import model, tokenizer  # Import from main
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    try:
        response_text = process_chat(request.user_input, model, tokenizer)
        return ChatResponse(response=response_text)
    except ValueError as e:
        logger.error(f"Chat service error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")
