
from pathlib import Path

from langchain_community.vectorstores import FAISS
from backend.services.embeddings import embeddings


def create_vector_store(
    chunks: list[dict],
    source_filename: str,
    path: str = "vectorstore"
):
    if not chunks:
        raise ValueError("No text chunks provided.")

    texts = []
    metadatas = []

    for chunk in chunks:
        texts.append(chunk["text"])

        metadatas.append({
            "page_number": chunk["page_number"],
            "source": source_filename
        })

    index_path = Path(path) / "index.faiss"

    if index_path.exists():
        vector_store = FAISS.load_local(
            folder_path=path,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )

        vector_store.add_texts(
            texts=texts,
            metadatas=metadatas
        )

        print(f"Added {len(texts)} chunks from {source_filename}")

    else:
        vector_store = FAISS.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas
        )

        print(f"Created new database with {len(texts)} chunks")

    return vector_store


def save_vector_store(vector_store, path: str = "vectorstore"):
    vector_store.save_local(path)
    print(f"Vector database saved at: {path}")


def load_vector_store(path: str = "vectorstore"):
    index_path = Path(path) / "index.faiss"

    if not index_path.exists():
        raise FileNotFoundError(
            "FAISS database not found. Please upload a PDF first."
        )

    vector_store = FAISS.load_local(
        folder_path=path,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store


def search_similar_documents(
    vector_store,
    query: str,
    source_filename: str,
    k: int = 3
):
    """
    Search only within the selected PDF document.
    """

    results = vector_store.similarity_search(
        query=query,
        k=k,
        filter={"source": source_filename}
    )

    return results
