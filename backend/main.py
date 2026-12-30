from fastapi import FastAPI

from backend.routes.document_routes import router as document_router
from backend.routes.chat_routes import router as chat_router


app = FastAPI(
    title="Document Intelligence RAG",
    description="AI-powered PDF document chatbot",
    version="1.0.0"
)


# Register API routers
app.include_router(document_router)
app.include_router(chat_router)


@app.get("/")
def home():
    return {
        "message": "Document Intelligence RAG API is running!"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "API is working properly"
    }