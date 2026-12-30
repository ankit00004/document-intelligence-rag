
from backend.services.text_splitter import split_text_into_chunks


def test_split_text_into_chunks():
    pages = [
        {
            "page_number": 1,
            "text": "Artificial Intelligence " * 60
        }
    ]

    chunks = split_text_into_chunks(pages)

    # At least one chunk should be generated
    assert len(chunks) > 1

    # Every chunk should contain text
    for chunk in chunks:
        assert chunk["text"]
        assert len(chunk["text"]) <= 500

    # Page number should be preserved
    assert all(chunk["page_number"] == 1 for chunk in chunks)


def test_split_text_preserves_multiple_page_numbers():
    pages = [
        {
            "page_number": 1,
            "text": "Python development " * 40
        },
        {
            "page_number": 2,
            "text": "Machine Learning " * 40
        }
    ]

    chunks = split_text_into_chunks(pages)

    page_numbers = {chunk["page_number"] for chunk in chunks}

    assert 1 in page_numbers
    assert 2 in page_numbers
