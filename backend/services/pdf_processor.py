
import fitz


def extract_text_from_pdf(file_path: str):
    """
    Extract text from every PDF page
    while preserving page numbers.
    """

    extracted_pages = []

    # Open PDF document safely
    with fitz.open(file_path) as document:

        # Extract text page by page
        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text().strip()

            if page_text:
                extracted_pages.append({
                    "page_number": page_number,
                    "text": page_text
                })

    return extracted_pages
