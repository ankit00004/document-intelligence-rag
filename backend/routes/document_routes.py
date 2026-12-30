
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path

from backend.services.pdf_processor import extract_text_from_pdf
from backend.services.text_splitter import split_text_into_chunks
from backend.services.vector_store import (
    create_vector_store,
    save_vector_store
)

# Create document router
router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

VECTORSTORE_DIR = "vectorstore"
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    # Validate filename and extension
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    filename = Path(file.filename).name
    file_path = UPLOAD_DIR / filename

    processing_completed = False

    try:
        # Read uploaded file
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty"
            )

        # Validate file size
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="PDF size cannot exceed 20 MB"
            )

        # Validate PDF signature
        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file"
            )

        # Prevent duplicate filename uploads
        if file_path.exists():
            raise HTTPException(
                status_code=409,
                detail="A PDF with this filename already exists."
            )

        # Save uploaded PDF
        with open(file_path, "wb") as pdf_file:
            pdf_file.write(content)

        # Extract page-wise text
        extracted_pages = extract_text_from_pdf(str(file_path))

        if not extracted_pages:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in PDF"
            )

        # Calculate extracted characters
        total_characters = sum(
            len(page["text"]) for page in extracted_pages
        )

        # Split text while preserving page numbers
        chunks = split_text_into_chunks(extracted_pages)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text chunks generated from PDF"
            )

        # Add document chunks to FAISS
        vector_store = create_vector_store(
            chunks=chunks,
            source_filename=filename,
            path=VECTORSTORE_DIR
        )

        # Save updated vector database
        save_vector_store(
            vector_store,
            VECTORSTORE_DIR
        )

        processing_completed = True

        return {
            "message": "PDF uploaded and processed successfully",
            "filename": filename,
            "total_pages": len(extracted_pages),
            "total_characters": total_characters,
            "total_chunks": len(chunks),
            "vector_database": "FAISS",
            "source_metadata": "Filename and page numbers stored"
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(error)}"
        )

    finally:
        # Remove incomplete uploaded PDF after failure
        if not processing_completed and file_path.exists():
            file_path.unlink()

        await file.close()
