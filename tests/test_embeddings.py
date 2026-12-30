
from backend.services import embeddings


class FakeEmbeddings:
    """Fake embedding model for testing without API calls."""

    def embed_query(self, text):
        return [0.1, 0.2, 0.3, 0.4]


def test_generate_embeddings(monkeypatch):
    sample_text = "Artificial Intelligence is transforming technology."

    # Replace real Gemini model with fake model
    monkeypatch.setattr(
        embeddings,
        "embeddings",
        FakeEmbeddings()
    )

    vector = embeddings.generate_embeddings(sample_text)

    assert isinstance(vector, list)
    assert len(vector) == 4
    assert vector == [0.1, 0.2, 0.3, 0.4]


def test_generate_embeddings_returns_vector(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "embeddings",
        FakeEmbeddings()
    )

    vector = embeddings.generate_embeddings("Test embedding")

    assert isinstance(vector, list)
    assert all(isinstance(value, float) for value in vector)
