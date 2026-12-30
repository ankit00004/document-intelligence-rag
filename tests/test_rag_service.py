
from types import SimpleNamespace

from backend.services import rag_service


class FakeLLM:
    """Fake LLM for offline testing."""

    def invoke(self, prompt):
        return SimpleNamespace(
            content="The document mentions Python, FastAPI, SQL and Machine Learning."
        )


def test_ask_question_returns_answer_and_sources(monkeypatch):

    fake_chunks = [
        SimpleNamespace(
            page_content="Python, FastAPI and Machine Learning.",
            metadata={
                "source": "resume.pdf",
                "page_number": 1
            }
        ),
        SimpleNamespace(
            page_content="Knowledge of SQL and Generative AI.",
            metadata={
                "source": "resume.pdf",
                "page_number": 2
            }
        )
    ]

    monkeypatch.setattr(
        rag_service,
        "load_vector_store",
        lambda path: "fake_vector_store"
    )

    monkeypatch.setattr(
        rag_service,
        "search_similar_documents",
        lambda store, query, k: fake_chunks
    )

    # Replace complete Gemini LLM object
    monkeypatch.setattr(
        rag_service,
        "llm",
        FakeLLM()
    )

    result = rag_service.ask_question(
        "What are the technical skills mentioned?"
    )

    assert "Python" in result["answer"]
    assert len(result["sources"]) == 2

    assert result["sources"][0] == {
        "filename": "resume.pdf",
        "page_number": 1
    }

    assert result["sources"][1] == {
        "filename": "resume.pdf",
        "page_number": 2
    }


def test_ask_question_rejects_empty_question():

    import pytest

    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.ask_question("   ")


def test_ask_question_handles_duplicate_sources(monkeypatch):

    fake_chunks = [
        SimpleNamespace(
            page_content="Python development.",
            metadata={
                "source": "resume.pdf",
                "page_number": 1
            }
        ),
        SimpleNamespace(
            page_content="FastAPI development.",
            metadata={
                "source": "resume.pdf",
                "page_number": 1
            }
        )
    ]

    monkeypatch.setattr(
        rag_service,
        "load_vector_store",
        lambda path: "fake_vector_store"
    )

    monkeypatch.setattr(
        rag_service,
        "search_similar_documents",
        lambda store, query, k: fake_chunks
    )

    monkeypatch.setattr(
        rag_service,
        "llm",
        FakeLLM()
    )

    result = rag_service.ask_question(
        "What skills are mentioned?"
    )

    assert len(result["sources"]) == 1
