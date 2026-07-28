# Document Q&A Search Tool

A lightweight document Q&A tool built with Python, Hugging Face Transformers,
and FAISS. It chunks text documents, embeds them with a pretrained sentence
transformer, indexes them with FAISS for fast semantic similarity search,
and runs a minimal retrieval-augmented (RAG-style) pipeline: a natural
language question is embedded, the most relevant chunks are retrieved, and
an extractive QA model pulls a direct answer out of the retrieved context.

## How it works

```
documents (.txt)
      |
      v
  chunker.py      -> splits into overlapping, token-sized Chunks
      |
      v
  embedder.py     -> sentence-transformers model turns each chunk into
                       a dense vector (e.g. all-MiniLM-L6-v2, 384-dim)
      |
      v
  indexer.py      -> FAISS IndexFlatIP stores vectors for fast
                       cosine-similarity search

  --- at query time ---

  question -> embedder.py -> query vector
                                  |
                                  v
                         indexer.py.search() -> top-k relevant chunks
                                  |
                                  v
                  qa_pipeline.py -> extractive QA model (DistilBERT
                                     fine-tuned on SQuAD) pulls the
                                     precise answer span out of the
                                     retrieved context
```

## Project structure

```
doc_qa_tool/
├── chunker.py       # tokenizes & splits documents into overlapping chunks
├── embedder.py       # wraps a sentence-transformers embedding model
├── indexer.py        # FAISS index build/search/save/load
├── qa_pipeline.py     # ties chunk -> embed -> index -> retrieve -> answer together
├── cli.py             # command-line interface to build an index and ask questions
├── sample_docs/       # a few .txt files about FAISS/embeddings/RAG to try it on
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

The first run will download two small pretrained models from Hugging Face
(the embedding model and the extractive QA model), so you'll need an
internet connection the first time.

## Usage

### 1. Build the index from the sample documents

```bash
python cli.py --docs sample_docs --build
```

This chunks the `.txt` files in `sample_docs/`, embeds every chunk, builds a
FAISS index, and saves it to disk (`doc_qa.index` + `doc_qa.meta`).

### 2. Ask questions

```bash
python cli.py
```

```
Index loaded. Ask a question (or type 'exit' to quit).

Q: What is FAISS used for?

A: efficient similarity search and clustering of dense vectors  (confidence: 0.71)

Sources used:
  [0.812] sample_docs/faiss_overview.txt: FAISS, developed by Meta AI Research, is a library for efficient similarity search...
  [0.734] sample_docs/rag_overview.txt: ...stores the embeddings in a vector index such as FAISS...
  [0.501] sample_docs/embeddings_overview.txt: ...
```

### 3. Use it on your own documents

Point `--docs` at any folder of `.txt` files:

```bash
python cli.py --docs /path/to/your/notes --build
python cli.py
```

### 4. Use it as a library in your own code

```python
from qa_pipeline import DocumentQA

qa = DocumentQA()
qa.add_documents(["sample_docs/faiss_overview.txt", "sample_docs/rag_overview.txt"])

result = qa.answer("What does RAG stand for?")
print(result.answer, result.answer_confidence)
for chunk in result.retrieved_chunks:
    print(chunk.score, chunk.source, chunk.text[:100])
```

## Design notes / things you can tune

- **Chunk size / overlap** (`chunker.py`): defaults are 200 tokens with a
  40-token overlap. Smaller chunks give more precise retrieval but less
  context per chunk; larger chunks give more context but can dilute
  relevance scores.
- **Embedding model** (`embedder.py`): `all-MiniLM-L6-v2` is small and fast.
  Swap in a larger model (e.g. `all-mpnet-base-v2`) for better accuracy at
  the cost of speed.
- **Index type** (`indexer.py`): uses `IndexFlatIP` (exact search) which is
  fine up to roughly hundreds of thousands of chunks. For larger corpora,
  swap in `faiss.IndexIVFFlat` or `faiss.IndexHNSWFlat` for approximate
  but much faster search.
- **Answer generation** (`qa_pipeline.py`): uses a small extractive QA model
  so no large generative LLM is required. If you want a more natural,
  synthesized answer (rather than an extracted span), swap the QA pipeline
  for a call to a generative model (local or API-based), passing the
  retrieved chunks as context in the prompt.
- **Persistence**: `DocumentQA.save()` / `.load()` let you build the index
  once and reuse it across sessions without re-embedding everything.

## Possible extensions

- Add support for `.pdf` / `.docx` inputs (extract text first, then reuse
  the same chunking pipeline).
- Swap the extractive QA step for a generative LLM call to produce
  more fluent, synthesized answers instead of extracted spans.
- Add a simple web UI (e.g. Streamlit or Gradio) on top of `qa_pipeline.py`.
- Track chunk-level metadata like page numbers for citation-style answers.
