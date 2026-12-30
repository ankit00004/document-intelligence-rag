
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.services.vector_store import (
    load_vector_store,
    search_similar_documents
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.2
)


def ask_question(question: str, filename: str):
    """
    Answer questions using only the selected PDF document.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not filename or not filename.strip():
        raise ValueError("Document filename cannot be empty.")

    vector_store = load_vector_store("vectorstore")

    relevant_chunks = search_similar_documents(
        vector_store=vector_store,
        query=question,
        source_filename=filename,
        k=3
    )

    if not relevant_chunks:
        return {
            "answer": "No relevant information found in the selected document.",
            "sources": []
        }

    context = "\n\n".join(
        f"[Source: {chunk.metadata.get('source', 'Unknown')}, "
        f"Page: {chunk.metadata.get('page_number', 'Unknown')}]\n"
        f"{chunk.page_content}"
        for chunk in relevant_chunks
    )

    prompt = f"""
You are a helpful document assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the answer is not available in the context,
clearly say that the information was not found
in the selected document.

Do not invent facts or sources.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    if isinstance(response.content, list):
        answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict)
            and item.get("type") == "text"
        )
    else:
        answer = response.content

    sources = []
    seen_sources = set()

    for chunk in relevant_chunks:
        source = chunk.metadata.get("source", "Unknown")
        page_number = chunk.metadata.get("page_number", "Unknown")

        source_key = (source, page_number)

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "filename": source,
                "page_number": page_number
            })

    return {
        "answer": answer,
        "sources": sources
    }
