
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text_into_chunks(pages: list[dict]):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    all_chunks = []

    # Process each PDF page separately
    for page in pages:

        page_number = page["page_number"]
        page_text = page["text"]

        # Split page text into smaller chunks
        chunks = text_splitter.split_text(page_text)

        # Preserve page number with every chunk
        for chunk in chunks:

            all_chunks.append({
                "text": chunk,
                "page_number": page_number
            })

    return all_chunks
