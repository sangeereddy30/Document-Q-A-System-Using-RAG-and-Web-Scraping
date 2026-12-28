import pytest
from src.web_scraping.web_pipeline import chunk_web_pages, retrieve_web_chunks


def test_chunk_web_pages_keeps_source_metadata():
    pages = [{"title": "Example", "url": "https://example.com", "content": "a" * 1200}]
    chunks = chunk_web_pages(pages, chunk_size=500, overlap=100)
    assert len(chunks) == 3
    assert chunks[0]["source_url"] == "https://example.com"
    assert chunks[0]["source_title"] == "Example"
    assert chunks[0]["source_type"] == "web"


def test_chunk_web_pages_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_web_pages([], chunk_size=100, overlap=100)


def test_retrieve_web_chunks_ranks_by_cosine_similarity():
    chunks = [
        {"text": "unrelated", "source_url": "https://a.test"},
        {"text": "relevant", "source_url": "https://b.test"},
    ]
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    results = retrieve_web_chunks(chunks, vectors, [0.0, 1.0], top_k=1)
    assert len(results) == 1
    assert results[0]["text"] == "relevant"
    assert results[0]["similarity"] == pytest.approx(1.0)
