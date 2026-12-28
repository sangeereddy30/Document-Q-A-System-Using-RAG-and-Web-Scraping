def split_pages(pages: list[dict], chunk_size: int = 900, overlap: int = 150) -> list[dict]:
    """Split each page separately so page-level citations remain accurate."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use chunk_size > 0 and 0 <= overlap < chunk_size.")
    chunks = []
    for page in pages:
        text = page["text"].strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    **{k: page[k] for k in ("source_filename", "page_number", "document_id")},
                    "chunk_id": len(chunks),
                    "text": piece,
                })
            if end == len(text):
                break
            start = end - overlap
    return chunks
