"""FAISS-backed in-memory vector store."""

from typing import List, Tuple

import faiss
import numpy as np


class VectorStore:
    """Stores text chunks and their embeddings; supports similarity search."""

    def __init__(self, embedding_dim: int) -> None:
        self._index = faiss.IndexFlatIP(embedding_dim)  # inner-product (cosine after normalisation)
        self._chunks: List[str] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add(self, chunks: List[str], embeddings: np.ndarray) -> None:
        """Add pre-computed embeddings and their source chunks."""
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks and embeddings must have the same length")
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """Return the top-k most similar (chunk, score) pairs."""
        query = query_embedding.reshape(1, -1).astype("float32")
        scores, indices = self._index.search(query, top_k)
        results: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self._chunks[idx], float(score)))
        return results

    def reset(self) -> None:
        """Clear all stored data."""
        self._index.reset()
        self._chunks.clear()
