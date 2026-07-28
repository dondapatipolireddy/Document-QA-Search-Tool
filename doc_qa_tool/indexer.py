"""
indexer.py
----------
Builds and queries a FAISS index over chunk embeddings, and keeps a
parallel lookup table so search results (vector ids) can be mapped back
to the original Chunk objects (text + source + chunk_id).
"""

import pickle
from typing import List, Tuple
import numpy as np
import faiss

from chunker import Chunk


class FaissIndex:
    def __init__(self, dim: int):
        """
        Args:
            dim: dimensionality of the embeddings (must match the embedder).
        """
        # IndexFlatIP = exact inner-product search. Combined with
        # L2-normalized embeddings, inner product == cosine similarity.
        # Flat is brute-force but perfectly fine for small/medium corpora
        # and guarantees exact (not approximate) nearest neighbors.
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: List[Chunk] = []  # position i <-> vector id i

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        """Add a batch of embeddings + their corresponding Chunk metadata."""
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks")
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        """Return the top_k (Chunk, similarity_score) pairs for a query vector."""
        query_embedding = query_embedding.reshape(1, -1)
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS pads with -1 if fewer than top_k results exist
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self, index_path: str, meta_path: str) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        faiss.write_index(self.index, index_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> "FaissIndex":
        """Reload a previously saved index + metadata."""
        index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            chunks = pickle.load(f)

        obj = cls.__new__(cls)  # bypass __init__ since we already have the index
        obj.index = index
        obj.chunks = chunks
        return obj
