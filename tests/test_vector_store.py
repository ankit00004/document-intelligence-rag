
import pytest
from langchain_core.embeddings import Embeddings

from backend.services import vector_store


class FakeEmbeddings(Embeddings):
    """Fake embeddings for offline FAISS testing."""

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        text = text.lower()

        if "framework" in text or "api" in text:
            return [1.0, 0.0]

        return [0.0, 1.0]


def test_create_save_load_and_search_vector_store(tmp_path, monkeypatch):

    monkeypatch.setattr(
        vector_store,
        "embeddings",
        FakeEmbeddings()
    )

    chunks = [
        {
            "text": "Python is a popular programming language.",
            "page_number": 1
        },
        {
            "text": "FastAPI is a Python framework used to build APIs.",
            "page_number": 2
        },
        {
            "text": "FAISS is used for similarity search.",
            "page_number": 3
        }
    ]

    database_path = str(tmp_path / "test_db")

    # Create FAISS database
    store = vector_store.create_vector_store(
        chunks=chunks,
        source_filename="sample.pdf",
        path=database_path
    )

    assert store is not None

    # Save database
    vector_store.save_vector_store(store, database_path)

    assert (tmp_path / "test_db" / "index.faiss").exists()
    assert (tmp_path / "test_db" / "index.pkl").exists()

    # Load database
    loaded_store = vector_store.load_vector_store(database_path)

    assert loaded_store is not None

    # Search documents
    results = vector_store.search_similar_documents(
        loaded_store,
        "Which framework is used to build Python APIs?",
        k=2
    )

    assert len(results) == 2
    assert any("FastAPI" in result.page_content for result in results)

    # Verify source metadata
    assert all(
        result.metadata["source"] == "sample.pdf"
        for result in results
    )


def test_create_vector_store_with_empty_chunks():
    with pytest.raises(ValueError, match="No text chunks provided"):
        vector_store.create_vector_store(
            chunks=[],
            source_filename="sample.pdf"
        )
