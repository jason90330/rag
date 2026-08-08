import os
import sys
import argparse
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from vector_store import get_vector_store
from rag_engine import get_rag_engine
from ocr_engine import get_ocr_engine

def main():
    parser = argparse.ArgumentParser(description="Surya OCR 2 + Qdrant RAG CLI")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest document into a collection")
    ingest_parser.add_argument("file_path", type=str, help="Path to PDF, image, or text file")
    ingest_parser.add_argument("--collection", type=str, default="default", help="Collection name (default: 'default')")

    # Collections command
    subparsers.add_parser("collections", help="List all index collections in Qdrant")

    # Documents command
    docs_parser = subparsers.add_parser("documents", help="List documents in a collection")
    docs_parser.add_argument("--collection", type=str, default="default", help="Collection name")

    # Query command
    query_parser = subparsers.add_parser("query", help="Query a collection")
    query_parser.add_argument("query_str", type=str, help="Question/search query")
    query_parser.add_argument("--collection", type=str, default="default", help="Collection name")

    # OCR test command
    ocr_parser = subparsers.add_parser("ocr", help="Run Surya OCR 2 on a file and print markdown text")
    ocr_parser.add_argument("file_path", type=str, help="Path to PDF or image file")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    vector_mgr = get_vector_store()
    rag = get_rag_engine()
    ocr = get_ocr_engine()

    if args.command == "collections":
        cols = vector_mgr.list_collections()
        print("\n=== Qdrant Vector Collections ===")
        for col in cols:
            print(f" - Collection: {col['name']} | Points: {col['points_count']} | Status: {col['status']}")
        print("==================================")

    elif args.command == "documents":
        docs = vector_mgr.list_documents(args.collection)
        print(f"\n=== Documents in Collection '{args.collection}' ===")
        for d in docs:
            print(f" - {d['file_name']} (Doc ID: {d['doc_id']}) | Chunks: {d['chunk_count']} | Timestamp: {d['timestamp']}")
        print("====================================================")

    elif args.command == "ingest":
        path = Path(args.file_path)
        res = rag.ingest_file(args.collection, path)
        print("\nIngestion Result:")
        print(res)

    elif args.command == "query":
        res = rag.query_collection(args.collection, args.query_str)
        print(f"\n=== Answer (Collection: '{args.collection}') ===")
        print(res["answer"])
        print("==================================================")
        print("\nSources:")
        for s in res.get("sources", []):
            print(f" [{s['source_index']}] {s['file_name']} (Score: {s['score']:.4f})")
            print(f"     Snippet: {s['snippet']}...")

    elif args.command == "ocr":
        path = Path(args.file_path)
        text = ocr.parse_file(path)
        print(f"\n=== Surya OCR 2 Output for {path.name} ===")
        print(text)
        print("===========================================")

if __name__ == "__main__":
    main()
