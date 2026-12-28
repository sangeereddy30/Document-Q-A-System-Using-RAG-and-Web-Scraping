from src.vector_store.faiss_manager import FaissStore

def test_faiss_returns_matching_metadata():
    store = FaissStore()
    docs = [
        {"text": "first", "source_filename": "a.pdf", "page_number": 1},
        {"text": "second", "source_filename": "b.pdf", "page_number": 2},
    ]
    store.build([[1.0, 0.0], [0.0, 1.0]], docs)
    result = store.search([0.9, 0.1], top_k=1)
    assert result[0]["source_filename"] == "a.pdf"
    assert result[0]["page_number"] == 1
