import fitz

def load_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract page text while preserving the original one-based PDF page number."""
    if not file_bytes.startswith(b"%PDF"):
        raise ValueError(f"{filename} does not appear to be a valid PDF.")
    pages = []
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = " ".join(page.get_text("text").split())
                if text:
                    pages.append({
                        "text": text,
                        "source_filename": filename,
                        "page_number": page_number,
                        "document_id": filename,
                    })
    except Exception as exc:
        raise ValueError(f"Could not read {filename}: {exc}") from exc
    return pages
