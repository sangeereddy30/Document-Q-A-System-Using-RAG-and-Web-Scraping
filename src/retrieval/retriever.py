def retrieve(store, query_vector: list[float], top_k: int = 4) -> list[dict]:
    """Return the Top-K passages most similar to the user's question."""
    return store.search(query_vector, top_k=top_k)
