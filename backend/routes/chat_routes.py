
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.rag_service import ask_question


# Create chat router
router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


# Define request body
class ChatRequest(BaseModel):
    question: str


# Ask question endpoint
@router.post("/ask")
async def chat_with_document(request: ChatRequest):

    try:
        # Validate question
        if not request.question.strip():
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        # Generate answer and retrieve sources
        result = ask_question(request.question)

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Chat request failed: {str(error)}"
        )
