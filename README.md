# AI-Powered Document Intelligence & RAG Chatbot

An AI-powered document intelligence application that enables users to upload PDF documents and interact with their content using natural language. Built with Python, FastAPI, Google Gemini, LangChain, FAISS, and Streamlit.

## Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline to retrieve relevant information from PDF documents and generate context-aware answers using Google Gemini.

Users can upload documents, ask questions in natural language, and receive AI-generated responses grounded in the retrieved document content, with source filenames and page references for better traceability.

## Key Features

- **PDF Upload:** Upload PDF documents through an interactive Streamlit interface.
- **Text Extraction:** Extract text from PDF pages using PyMuPDF.
- **Intelligent Text Chunking:** Split extracted content into manageable chunks using LangChain.
- **Vector Embeddings:** Generate semantic embeddings using Google Gemini Embedding.
- **Vector Search:** Store and retrieve document embeddings using FAISS.
- **Multiple Document Support:** Process multiple PDF documents sequentially.
- **RAG-Based Question Answering:** Generate context-aware answers using retrieved document content and Gemini.
- **Source References:** Display source filenames and page numbers alongside answers.
- **REST API:** Backend endpoints developed using FastAPI.
- **Interactive Chat Interface:** Ask questions and view responses through Streamlit.
- **Input Validation:** Validate uploaded PDF files and handle invalid requests.
- **Automated Testing:** Test core application services using Pytest.

## Technology Stack

| Category               | Technologies     |
| ---------------------- | ---------------- |
| Programming Language   | Python           |
| Backend                | FastAPI          |
| Frontend               | Streamlit        |
| LLM                    | Google Gemini    |
| Embeddings             | Gemini Embedding |
| RAG Framework          | LangChain        |
| Vector Database        | FAISS            |
| PDF Processing         | PyMuPDF          |
| Environment Management | Python-dotenv    |
| Testing                | Pytest           |

## Project Architecture

```text
document-intelligence-rag/
│
├── backend/
│   ├── main.py
│   ├── routes/
│   │   ├── document_routes.py
│   │   └── chat_routes.py
│   │
│   ├── services/
│   │   ├── pdf_processor.py
│   │   ├── text_splitter.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   └── rag_service.py
│   │
│   └── core/
│
├── frontend/
│   └── app.py
│
├── data/
│   └── uploads/
│
├── vectorstore/
│
├── tests/
│   ├── __init__.py
│   ├── test_embeddings.py
│   ├── test_pdf_processor.py
│   ├── test_rag_service.py
│   ├── test_text_splitter.py
│   └── test_vector_store.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Application Workflow

1. User uploads a PDF through the Streamlit interface.
2. FastAPI receives and validates the uploaded file.
3. PyMuPDF extracts text while preserving page numbers.
4. LangChain splits the extracted text into smaller chunks.
5. Google Gemini generates vector embeddings for the chunks.
6. FAISS stores the embeddings along with document metadata.
7. User submits a question through the chat interface.
8. The RAG service retrieves relevant document chunks using similarity search.
9. Google Gemini generates an answer using the retrieved context.
10. The application displays the answer with source filenames and page references.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ankit00004/document-intelligence-rag.git
cd document-intelligence-rag
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your actual API key to GitHub.

### 5. Start the FastAPI backend

```bash
python -m uvicorn backend.main:app --reload
```

Backend API: `http://127.0.0.1:8000`

Interactive API documentation: `http://127.0.0.1:8000/docs`

### 6. Start the Streamlit frontend

Open another terminal, activate the virtual environment, and run:

```bash
python -m streamlit run frontend/app.py
```

Frontend: `http://localhost:8501`

## API Endpoints

| Method | Endpoint            | Description                           |
| ------ | ------------------- | ------------------------------------- |
| GET    | `/`                 | Check API status                      |
| GET    | `/health`           | Health check                          |
| POST   | `/documents/upload` | Upload and process a PDF              |
| POST   | `/chat/ask`         | Ask a question about document content |

## Running Tests

Run the automated test suite:

```bash
python -m pytest -v
```

The project test suite currently contains 13 passing tests covering PDF processing, text chunking, vector storage, and RAG service behaviour.

## Security and Configuration

- API credentials are stored in environment variables.
- `.env` is excluded from version control.
- Uploaded PDFs and generated vector database files are excluded from Git tracking.
- Uploaded files are validated before processing.

## Future Improvements

- Deploy the application to a cloud platform.
- Add document management and deletion functionality.
- Improve retrieval accuracy with advanced ranking strategies.
- Add support for additional document formats.
- Introduce user authentication and document-level access control.

## Author

**Ankit Bhardwaj**

- GitHub: [ankit00004](https://github.com/ankit00004)

---

_Built as a practical implementation of Retrieval-Augmented Generation, semantic search, and LLM-powered document intelligence._
