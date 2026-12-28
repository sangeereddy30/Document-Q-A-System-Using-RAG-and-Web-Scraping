"""Gemini embedding client with batched requests and 429-aware retries."""

import re
import time
from google import genai


class GeminiEmbeddings:
    """Create document/query vectors in the same Gemini embedding space.

    Document chunks are sent in batches to avoid one API request per chunk.
    """

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", batch_size: int = 32):
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY in your .env file.")
        if batch_size < 1 or batch_size > 100:
            raise ValueError("batch_size must be between 1 and 100.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.batch_size = batch_size

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []

        for attempt in range(4):
            try:
                result = self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config={"task_type": task_type},
                )
                vectors = [list(item.values) for item in result.embeddings]
                if len(vectors) != len(texts):
                    raise RuntimeError(
                        f"Gemini returned {len(vectors)} embeddings for {len(texts)} inputs."
                    )
                return vectors
            except Exception as exc:
                message = str(exc)
                is_rate_limit = "429" in message or "RESOURCE_EXHAUSTED" in message
                if not is_rate_limit or attempt == 3:
                    raise

                # Honor Gemini's suggested retry delay when it is present.
                match = re.search(r"retry in ([0-9.]+)s", message, re.IGNORECASE)
                wait_seconds = float(match.group(1)) + 1 if match else min(60 * (attempt + 1), 180)
                time.sleep(wait_seconds)

        raise RuntimeError("Embedding retries exhausted.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents in batches; output order matches input order."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch, "RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text], "RETRIEVAL_QUERY")[0]
