
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.rag_service import ask_question


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


class ChatRequest(BaseModel):
    question: str
    filename: str


@router.post("/ask")
async def chat_with_document(request: ChatRequest):

    try:
        if not request.question.strip():
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        if not request.filename.strip():
            raise HTTPException(
                status_code=400,
                detail="Document filename is required."
            )

        result = ask_question(
            question=request.question,
            filename=request.filename
        )

        return {
            "question": request.question,
            "filename": request.filename,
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
