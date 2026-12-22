import os
import sys
import argparse
from dotenv import load_dotenv
from rag_system import DocumentParser, VectorStore

def main():
    load_dotenv()
    
    groq_key = os.getenv("GROQ_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")
    pinecone_index = os.getenv("PINECONE_INDEX_NAME")

    if not groq_key:
        print("[Error] GROQ_API_KEY is not set in the environment or .env file.")
        print("Please edit the .env file in this directory and provide your key.")
        sys.exit(1)
        
    parser = argparse.ArgumentParser(description="Agentic RAG CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDF/DOCX files into the database")
    ingest_parser.add_argument("--dir", type=str, help="Directory containing PDF/DOCX files")
    ingest_parser.add_argument("--files", nargs="+", help="Individual PDF/DOCX files to ingest")
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG model")
    query_parser.add_argument("query_str", type=str, help="The query string")
    
    args = parser.parse_args()
    
    # Initialize VectorStore (Use Pinecone if credentials are set, otherwise Local fallback)
    use_pinecone = bool(pinecone_key and pinecone_index)
    store = VectorStore(
        use_pinecone=use_pinecone,
        pinecone_api_key=pinecone_key,
        index_name=pinecone_index,
        groq_api_key=groq_key
    )
    
    if args.command == "ingest":
        files_to_parse = []
        if args.dir:
            if os.path.exists(args.dir):
                for f in os.listdir(args.dir):
                    if f.lower().endswith(('.pdf', '.docx')):
                        files_to_parse.append(os.path.join(args.dir, f))
            else:
                print(f"[Error] Directory not found: {args.dir}")
                sys.exit(1)
        elif args.files:
            for f in args.files:
                if os.path.exists(f):
                    files_to_parse.append(f)
                else:
                    print(f"[Warning] File not found: {f}")
        else:
            print("[Error] Please specify either --dir or --files to ingest.")
            sys.exit(1)
            
        if not files_to_parse:
            print("[Info] No PDF or DOCX files found to ingest.")
            sys.exit(0)
            
        parsed_docs = []
        for filepath in files_to_parse:
            parsed = DocumentParser.parse_file(filepath)
            if parsed:
                parsed_docs.append(parsed)
                
        if parsed_docs:
            print(f"[Ingest] Parsing and indexing {len(parsed_docs)} documents...")
            store.add_documents(parsed_docs)
            print("[Ingest] Ingestion completed successfully.")
        else:
            print("[Ingest] No valid documents were parsed.")
            
    elif args.command == "query":
        query_str = args.query_str
        print(f"[Query] Running query: '{query_str}'")
        
        chunk_count, _ = store.index_summary()
        if chunk_count == 0:
            print("[Warning] The vector store index is currently empty.")
            print("Please run the 'ingest' command first to load some documents.")
            sys.exit(1)
            
        result = store.query(query_str)
        
        print("\n" + "=" * 40)
        print("FINAL RESULTS")
        print("=" * 40)
        print(f"Status: {result['status'].upper()}")
        print(f"Iterations run: {result['iterations']}")
        print(f"\nAnswer:\n{result['answer']}")
        print("=" * 40)
        
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
