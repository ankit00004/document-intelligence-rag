
from pathlib import Path

from langchain_community.vectorstores import FAISS
from backend.services.embeddings import embeddings


def create_vector_store(
    chunks: list[dict],
    source_filename: str,
    path: str = "vectorstore"
):
    """
    Add PDF text chunks to an existing FAISS database
    or create a new database if one does not exist.
    """

    if not chunks:
        raise ValueError("No text chunks provided.")

    texts = []
    metadatas = []

    # Prepare text and metadata
    for chunk in chunks:

        texts.append(chunk["text"])

        metadatas.append({
            "page_number": chunk["page_number"],
            "source": source_filename
        })

    # Check whether FAISS database already exists
    index_path = Path(path) / "index.faiss"

    if index_path.exists():

        # Load existing database
        vector_store = FAISS.load_local(
            folder_path=path,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )

        # Add new PDF chunks to existing database
        vector_store.add_texts(
            texts=texts,
            metadatas=metadatas
        )

        print(f"Added {len(texts)} chunks from {source_filename}")

    else:

        # Create a new FAISS database
        vector_store = FAISS.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas
        )

        print(f"Created new database with {len(texts)} chunks")

    return vector_store


def save_vector_store(vector_store, path: str = "vectorstore"):
    """
    Save FAISS database locally.
    """

    vector_store.save_local(path)

    print(f"Vector database saved at: {path}")


def load_vector_store(path: str = "vectorstore"):
    """
    Load previously saved FAISS database.
    """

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
    k: int = 3
):
    """
    Find relevant document chunks with source metadata.
    """

    results = vector_store.similarity_search(
        query=query,
        k=k
    )

    return results
