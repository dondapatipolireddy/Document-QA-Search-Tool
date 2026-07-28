"""
cli.py
------
Simple command-line interface:

  Build an index from a folder of .txt files, then ask questions
  against it interactively.

Usage:
  python cli.py --docs sample_docs --build
  python cli.py            # loads saved index and starts Q&A loop
"""

import argparse
import glob
import os

from qa_pipeline import DocumentQA

INDEX_PATH = "doc_qa.index"
META_PATH = "doc_qa.meta"


def build_index(docs_dir: str):
    filepaths = sorted(glob.glob(os.path.join(docs_dir, "*.txt")))
    if not filepaths:
        print(f"No .txt files found in {docs_dir}")
        return

    print(f"Found {len(filepaths)} document(s). Building index...")
    qa = DocumentQA()
    qa.add_documents(filepaths)
    qa.save(INDEX_PATH, META_PATH)
    print(f"Index built and saved to {INDEX_PATH} / {META_PATH}")


def run_qa_loop():
    if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
        print("No saved index found. Run with --docs <folder> --build first.")
        return

    qa = DocumentQA()
    qa.load(INDEX_PATH, META_PATH)
    print("Index loaded. Ask a question (or type 'exit' to quit).")

    while True:
        question = input("\nQ: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = qa.answer(question, top_k=5)

        if result.answer:
            print(f"\nA: {result.answer}  (confidence: {result.answer_confidence:.2f})")
        else:
            print("\nNo confident direct answer found. Top matching passages:")

        print("\nSources used:")
        for rc in result.retrieved_chunks:
            snippet = rc.text[:150].replace("\n", " ")
            print(f"  [{rc.score:.3f}] {rc.source}: {snippet}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Q&A Search Tool")
    parser.add_argument("--docs", type=str, default="sample_docs", help="Folder of .txt files to index")
    parser.add_argument("--build", action="store_true", help="Build a new index from --docs")
    args = parser.parse_args()

    if args.build:
        build_index(args.docs)
    else:
        run_qa_loop()
