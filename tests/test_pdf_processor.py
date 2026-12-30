
import fitz
import pytest

from backend.services.pdf_processor import extract_text_from_pdf


@pytest.fixture
def sample_pdf(tmp_path):
    """
    Create a temporary PDF for testing.
    """

    pdf_path = tmp_path / "sample_test.pdf"

    document = fitz.open()

    # Create first page
    page1 = document.new_page()
    page1.insert_text(
        (50, 50),
        "Artificial Intelligence and Python Testing"
    )

    # Create second page
    page2 = document.new_page()
    page2.insert_text(
        (50, 50),
        "Machine Learning and FastAPI Development"
    )

    document.save(pdf_path)
    document.close()

    return pdf_path


def test_extract_text_from_pdf(sample_pdf):
    """
    Test text extraction from a PDF.
    """

    extracted_pages = extract_text_from_pdf(str(sample_pdf))

    assert len(extracted_pages) == 2

    assert extracted_pages[0]["page_number"] == 1
    assert "Artificial Intelligence" in extracted_pages[0]["text"]

    assert extracted_pages[1]["page_number"] == 2
    assert "Machine Learning" in extracted_pages[1]["text"]


def test_extract_text_returns_page_metadata(sample_pdf):

    extracted_pages = extract_text_from_pdf(str(sample_pdf))

    for page in extracted_pages:
        assert "page_number" in page
        assert "text" in page
        assert isinstance(page["text"], str)
