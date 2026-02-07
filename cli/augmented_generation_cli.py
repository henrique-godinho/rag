import argparse

from augmented_generation import rag

def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    args = parser.parse_args()

    match args.command:
        case "rag":
            results, rag_response = rag(args.query)
            print(f"Search Results:")
            for res in results:
                print(f"    - {res["title"]}")
            print("RAG Response:")
            print(rag_response)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()