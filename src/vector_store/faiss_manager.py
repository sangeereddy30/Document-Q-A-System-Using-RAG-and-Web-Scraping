import faiss
import numpy as np

class FaissStore:
    """Small in-memory FAISS index with its matching passage metadata."""
    def __init__(self):
        self.index = None
        self.documents = []

    def build(self, vectors: list[list[float]], documents: list[dict]) -> None:
        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim != 2 or len(matrix) != len(documents) or len(matrix) == 0:
            raise ValueError("Vectors and documents must be non-empty and have matching lengths.")
        faiss.normalize_L2(matrix)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)
        self.documents = documents

    def search(self, query_vector: list[float], top_k: int = 4) -> list[dict]:
        if self.index is None:
            return []
        vector = np.asarray([query_vector], dtype="float32")
        if vector.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match the document index.")
        faiss.normalize_L2(vector)
        scores, indices = self.index.search(vector, min(top_k, len(self.documents)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                item = dict(self.documents[int(idx)])
                item["similarity"] = float(score)
                results.append(item)
        return results
