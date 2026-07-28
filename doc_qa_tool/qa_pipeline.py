"""
qa_pipeline.py
--------------
Ties everything together into a minimal RAG-style document Q&A system:

  documents -> chunk -> embed -> FAISS index          (build phase)
  question  -> embed -> FAISS search -> top chunks     (retrieval phase)
  top chunks -> extractive QA model -> final answer     (answer phase)

The "answer" stage uses a small extractive question-answering model
(distilbert-base-cased-distilled-squad) to pull a precise answer span
out of the retrieved context, and falls back to returning the raw
retrieved chunks if no confident answer is found. This keeps the whole
pipeline lightweight (no large generative LLM required) while still
producing a direct answer instead of just a list of passages.
"""

from typing import List, Optional
from dataclasses import dataclass

from chunker import DocumentChunker, Chunk
from embedder import Embedder
from indexer import FaissIndex


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


@dataclass
class QAResult:
    question: str
    answer: Optional[str]
    answer_confidence: Optional[float]
    retrieved_chunks: List[RetrievedChunk]


class DocumentQA:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        qa_model: str = "distilbert-base-cased-distilled-squad",
        chunk_size: int = 200,
        chunk_overlap: int = 40,
        use_extractive_answer: bool = True,
    ):
        self.chunker = DocumentChunker(
            tokenizer_name=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.embedder = Embedder(model_name=embedding_model)
        self.index = FaissIndex(dim=self.embedder.dim)

        self.use_extractive_answer = use_extractive_answer
        self._qa_pipeline = None  # lazy-loaded, only if needed
        self._qa_model_name = qa_model

    # ---------- Build phase ----------

    def add_documents(self, filepaths: List[str]) -> None:
        """Chunk + embed + index a list of text files."""
        chunks: List[Chunk] = self.chunker.chunk_documents(filepaths)
        if not chunks:
            return
        embeddings = self.embedder.embed([c.text for c in chunks])
        self.index.add(embeddings, chunks)

    def add_raw_text(self, text: str, source: str = "inline") -> None:
        """Chunk + embed + index a raw string (no file needed)."""
        chunks = self.chunker.chunk_text(text, source=source)
        if not chunks:
            return
        embeddings = self.embedder.embed([c.text for c in chunks])
        self.index.add(embeddings, chunks)

    def save(self, index_path: str = "doc_qa.index", meta_path: str = "doc_qa.meta") -> None:
        self.index.save(index_path, meta_path)

    def load(self, index_path: str = "doc_qa.index", meta_path: str = "doc_qa.meta") -> None:
        self.index = FaissIndex.load(index_path, meta_path)

    # ---------- Query phase ----------

    def retrieve(self, question: str, top_k: int = 5) -> List[RetrievedChunk]:
        """Embed the question and pull the top_k most similar chunks."""
        query_vec = self.embedder.embed_one(question)
        raw_results = self.index.search(query_vec, top_k=top_k)
        return [RetrievedChunk(text=c.text, source=c.source, score=s) for c, s in raw_results]

    def _load_qa_pipeline(self):
        if self._qa_pipeline is None:
            from transformers import pipeline
            self._qa_pipeline = pipeline("question-answering", model=self._qa_model_name)
        return self._qa_pipeline

    def answer(self, question: str, top_k: int = 5) -> QAResult:
        """Full RAG-style flow: retrieve relevant chunks, then extract a
        direct answer span from the best matching context."""
        retrieved = self.retrieve(question, top_k=top_k)

        if not retrieved:
            return QAResult(question=question, answer=None, answer_confidence=None, retrieved_chunks=[])

        answer_text = None
        confidence = None

        if self.use_extractive_answer:
            qa = self._load_qa_pipeline()
            # Concatenate top chunks (most relevant first) as context,
            # capped to keep the extractive model's input reasonable.
            context = " ".join(rc.text for rc in retrieved[:3])
            try:
                result = qa(question=question, context=context)
                answer_text = result.get("answer")
                confidence = result.get("score")
            except Exception:
                # If extraction fails for any reason, fall back gracefully
                # to just returning the retrieved passages.
                answer_text = None
                confidence = None

        return QAResult(
            question=question,
            answer=answer_text,
            answer_confidence=confidence,
            retrieved_chunks=retrieved,
        )
