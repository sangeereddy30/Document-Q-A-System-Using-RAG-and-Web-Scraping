import pytest
from src.document_processing.chunker import split_pages

def test_chunking_preserves_page_metadata():
    pages = [{"text": "abcdefghij", "source_filename": "a.pdf", "page_number": 3, "document_id": "a"}]
    chunks = split_pages(pages, chunk_size=6, overlap=2)
    assert [c["text"] for c in chunks] == ["abcdef", "efghij"]
    assert all(c["page_number"] == 3 for c in chunks)
    assert all(c["source_filename"] == "a.pdf" for c in chunks)

def test_invalid_chunk_settings():
    with pytest.raises(ValueError):
        split_pages([], chunk_size=10, overlap=10)
