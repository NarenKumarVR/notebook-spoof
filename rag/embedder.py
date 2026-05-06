"""Local embeddings via sentence-transformers (no API key required)."""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

_DEFAULT_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    """Wraps a sentence-transformers model for generating text embeddings."""

    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        """Return a (N, D) float32 numpy array of embeddings."""
        return self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

    def embed_one(self, text: str) -> np.ndarray:
        """Return a (D,) float32 numpy array for a single text."""
        return self.embed([text])[0]
