# AI-Powered Document Intelligence & RAG Chatbot

An AI-powered document intelligence application that allows users to upload PDF documents and interact with their content using natural language. Built using Python, FastAPI, Google Gemini, LangChain, FAISS and Streamlit.

## Overview

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded PDF documents and generate context-aware answers.

Instead of manually searching through lengthy documents, users can ask questions and receive answers grounded in the document content, along with source filenames and page references.

## Key Features

- **PDF Upload:** Upload PDF documents through an interactive interface.
- **Text Extraction:** Extract text from PDF pages using PyMuPDF.
- **Intelligent Text Chunking:** Split extracted content into smaller chunks using LangChain.
- **Vector Embeddings:** Generate semantic embeddings using Google Gemini.
- **Vector Database:** Store and retrieve document embeddings using FAISS.
- **Multiple Document Support:** Process multiple PDF documents sequentially.
- **AI-Powered Question Answering:** Generate context-aware responses using Gemini.
- **Source References:** Display source filenames and page numbers with answers.
- **REST API:** Backend APIs developed using FastAPI.
- **Interactive Interface:** User-friendly frontend built with Streamlit.
- **Input Validation:** Validate uploaded PDF files and handle invalid requests.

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
| Environment Management | Python dotenv    |
| Testing                | Pytest           |

## Project Architecture

```text
document-intelligence-rag/
│
├── backend/
│   ├── main.py
│   │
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
│   ├── test_pdf_processor.py
│   ├── test_text_splitter.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   └── test_rag_service.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## How It Works

1. User uploads a PDF document through the Streamlit interface.
2. FastAPI receives and validates the uploaded PDF.
3. PyMuPDF extracts text while preserving page numbers.
4. LangChain splits the extracted text into smaller chunks.
5. Gemini generates embeddings for the text chunks.
6. FAISS stores the embeddings with document metadata.
7. User submits a natural-language question.
8. FAISS retrieves the most relevant document chunks.
9. Gemini generates an answer using the retrieved context.
10. The application displays the answer with source document and page references.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/document-intelligence-rag.git
cd document-intelligence-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

Add your Google Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Do not commit your `.env` file or expose your API key publicly.

### 5. Start the Backend

Open the first terminal and execute:

```bash
python -m uvicorn backend.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

FastAPI Swagger Documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the Frontend

Open a second terminal, activate the virtual environment and execute:

```bash
python -m streamlit run frontend/app.py
```

Frontend:

`http://localhost:8501`

## API Endpoints

| Method | Endpoint            | Description                            |
| ------ | ------------------- | -------------------------------------- |
| GET    | `/`                 | Check API status                       |
| GET    | `/health`           | Health check                           |
| POST   | `/documents/upload` | Upload and process PDF                 |
| POST   | `/chat/ask`         | Ask questions about uploaded documents |

### Example Chat Request

```json
{
  "question": "What are the technical skills mentioned in the document?"
}
```

## Running Tests

The project includes automated tests using Pytest.

Run the complete test suite:

```bash
python -m pytest -v
```

### Test Coverage

- PDF text extraction and page metadata.
- Text chunking and page number preservation.
- Embedding generation wrapper.
- FAISS database creation, saving, loading and searching.
- RAG response generation and source references.
- Empty question validation.
- Duplicate source handling.

The current automated test suite contains **11 passing tests**. External Gemini calls are mocked in unit tests to avoid unnecessary API requests.

## Future Improvements

- Document deletion and management.
- Improved document processing and error handling.
- Support for additional document formats.
- Conversation history and session management.
- Improved retrieval strategies and reranking.
- Deployment and production monitoring.

## Author

**Ankit Bhardwaj**

GitHub: (https://github.com/ankit00004)

LinkedIn: (https://www.linkedin.com/)
