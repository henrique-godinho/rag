#!/usr/bin/env python3

import argparse
from keyword_search import search_command
from inverted_index import InvertedIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    build_parser = subparsers.add_parser("build", help="Save data to disk")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            resutls = search_command(args.query)
            for i, res in enumerate(resutls, start=1):
                print(f"{i}. {res}")
        case "build":
            ividx = InvertedIndex()
            ividx.build()
            ividx.save()
            docs = ividx.get_documents('merida')
            print(f"First document for token 'merida' = {docs[0]}")

        case _:
            parser.print_help()
    

if __name__ == "__main__":
    main()