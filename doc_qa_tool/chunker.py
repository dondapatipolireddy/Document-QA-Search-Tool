"""
chunker.py
----------
Splits raw documents into overlapping, token-aware chunks so that each
chunk is small enough to embed meaningfully but large enough to retain
context. Overlap between chunks helps avoid losing information that
straddles a chunk boundary.
"""

from dataclasses import dataclass
from typing import List
from transformers import AutoTokenizer


@dataclass
class Chunk:
    """A single chunk of text plus metadata about where it came from."""
    text: str
    source: str      # e.g. filename
    chunk_id: int     # index of this chunk within its source document


class DocumentChunker:
    def __init__(
        self,
        tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 200,      # tokens per chunk
        chunk_overlap: int = 40,    # tokens shared between consecutive chunks
    ):
        """
        Args:
            tokenizer_name: HF model whose tokenizer we use to measure
                chunk length (should match the embedding model so chunk
                sizes roughly line up with the model's real token budget).
            chunk_size: target number of tokens per chunk.
            chunk_overlap: number of tokens repeated between consecutive
                chunks to preserve context across boundaries.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, source: str = "unknown") -> List[Chunk]:
        """Tokenize `text`, then slide a window over the tokens to build
        overlapping chunks, decoding each window back to a string."""
        # Normalize whitespace so token counts aren't skewed by formatting
        text = " ".join(text.split())
        if not text:
            return []

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)

        chunks: List[Chunk] = []
        start = 0
        chunk_id = 0
        step = self.chunk_size - self.chunk_overlap

        while start < len(token_ids):
            end = min(start + self.chunk_size, len(token_ids))
            window_ids = token_ids[start:end]
            chunk_str = self.tokenizer.decode(window_ids, skip_special_tokens=True)

            chunks.append(Chunk(text=chunk_str, source=source, chunk_id=chunk_id))
            chunk_id += 1

            if end == len(token_ids):
                break
            start += step

        return chunks

    def chunk_file(self, filepath: str) -> List[Chunk]:
        """Read a plain-text file and chunk its contents."""
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        return self.chunk_text(text, source=filepath)

    def chunk_documents(self, filepaths: List[str]) -> List[Chunk]:
        """Chunk multiple files and return one combined list of Chunks."""
        all_chunks: List[Chunk] = []
        for path in filepaths:
            all_chunks.extend(self.chunk_file(path))
        return all_chunks
