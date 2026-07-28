"""
embedder.py
-----------
Wraps a pretrained sentence-transformer model to turn text (chunks or
queries) into dense vector embeddings suitable for similarity search.
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Args:
            model_name: any sentence-transformers model. all-MiniLM-L6-v2
                is small, fast, and a solid default for semantic search.
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str], batch_size: int = 32, normalize: bool = True) -> np.ndarray:
        """Embed a list of strings, returning a (n, dim) float32 array.

        normalize=True L2-normalizes each vector so that inner-product
        search in FAISS is equivalent to cosine similarity search.
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        return embeddings.astype("float32")

    def embed_one(self, text: str, normalize: bool = True) -> np.ndarray:
        """Convenience method for embedding a single string (e.g. a query)."""
        return self.embed([text], normalize=normalize)[0]
