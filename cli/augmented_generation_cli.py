import argparse

from augmented_generation import rag, summarize, citations, question

def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    sum_parser = subparsers.add_parser("summarize", help="Summarize")
    sum_parser.add_argument("query", type=str, help="Query to summarize")
    sum_parser.add_argument("--limit", type=int, default=5)

    citations_parser = subparsers.add_parser("citations", help="Add citations to response")
    citations_parser.add_argument("query", type=str, help="Query to search")
    citations_parser.add_argument("--limit", type=int, default=5)

    question_parser = subparsers.add_parser("question", help="question to be answered")
    question_parser.add_argument("question", type=str)
    question_parser.add_argument("--limit", type=int, default=5)
    
    args = parser.parse_args()

    match args.command:
        case "rag":
            results, rag_response = rag(args.query)
            print(f"Search Results:")
            for res in results:
                print(f"    - {res["title"]}")
            print("RAG Response:")
            print(rag_response)
        case "summarize":
            results, summarize_response = summarize(args.query, args.limit)
            print(f"Search Results:")
            for res in results:
                print(f"    - {res["title"]} ")
            print("LLM Summary:")
            print({summarize_response})
        case "citations":
            results, citations_response = citations(args.query, args.limit)
            print("Search Results:")
            for res in results:
                print(f"    - {res["title"]}")
            print()
            print("LLM Answer:")
            print(citations_response)
        case "question":
            results, answer = question(args.question, args.limit)
            print(f"Search Results:")
            for res in results:
                print(f"    - {res["title"]}")
            print("Answer:")
            print({answer})
            
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()