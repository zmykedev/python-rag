# CLI entry point — provides 'ingest' and 'query' commands for the RAG pipeline.

import argparse
import sys
from dotenv import load_dotenv

load_dotenv()

from rag.loader import load_directory
from rag.chunker import chunk_documents
from rag.embedder import embed_texts
from rag import vectorstore
from rag import llm


def cmd_ingest(args: argparse.Namespace) -> None:
    """Run the ingest pipeline: load → chunk → embed → index."""
    print("Loading documents...")
    documents = load_directory(args.path)
    if not documents:
        print(f"No supported documents found in '{args.path}'.")
        sys.exit(1)

    print(f"Loaded {len(documents)} document(s). Chunking...")
    chunks = chunk_documents(documents, chunk_size=500, overlap=50)

    print(f"Created {len(chunks)} chunks. Generating embeddings...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    print("Indexing into ChromaDB...")
    vectorstore.add_documents(chunks, embeddings)

    print(f"Indexed {len(chunks)} chunks into ChromaDB. Done.")


def cmd_query(args: argparse.Namespace) -> None:
    """Run the query pipeline: embed question → retrieve chunks → generate answer."""
    question = args.question

    query_embeddings = embed_texts([question])
    query_embedding = query_embeddings[0]

    context_chunks = vectorstore.query(query_embedding, top_k=5)
    if not context_chunks:
        print("No relevant documents found. Have you run 'ingest' yet?")
        sys.exit(1)

    answer = llm.generate_answer(question, context_chunks)
    print(f"Answer: {answer}")


def build_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Python RAG system for document analysis.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load and index documents.")
    ingest_parser.add_argument(
        "--path",
        required=True,
        help="Path to a folder containing documents (.pdf, .docx, .txt).",
    )

    query_parser = subparsers.add_parser("query", help="Ask a question about indexed documents.")
    query_parser.add_argument(
        "--question",
        required=True,
        help="The question to answer using the indexed documents.",
    )

    return parser


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate command."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)


if __name__ == "__main__":
    main()
