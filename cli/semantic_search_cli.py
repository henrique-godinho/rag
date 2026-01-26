#!/usr/bin/env python3

import argparse
from semantic_search import verify_model, embed_text, verify_embeddings, embed_query_text, search, chunk_command, semantic_chunk_command, embed_chunks_command, search_chunked_command

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="verify model")
    embed_text_parser = subparsers.add_parser("embed_text", help="returns embed text dimensions")
    embed_text_parser.add_argument("text", type=str, help="text to embed")

    subparsers.add_parser("verify_embeddings", help="verify embeddings")

    embed_query_parser = subparsers.add_parser("embedquery", help="embed query")
    embed_query_parser.add_argument("query", type=str, help="query to be embedded")

    search_query_parser = subparsers.add_parser("search", help="search query")
    search_query_parser.add_argument("search", type=str, help="search command")
    search_query_parser.add_argument("--limit", type=int, nargs='?', default=5, help="limit number of results")

    chunk_parser = subparsers.add_parser("chunk", help="chunk long text into smaller groups")
    chunk_parser.add_argument("text", type=str, help="text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, default=200)
    chunk_parser.add_argument("--overlap", type=int, default=0)

    semantic_chunk = subparsers.add_parser("semantic_chunk", help="use semantic chunk instead of word based")
    semantic_chunk.add_argument("text", type=str, help="text to chunk")
    semantic_chunk.add_argument("--max-chunk-size", type=int, default=5)
    semantic_chunk.add_argument("--overlap", type=int, default=2)

    embed_chunks_parser = subparsers.add_parser("embed_chunks", help="embed chunks")

    search_chunked = subparsers.add_parser("search_chunked", help="search chunked")
    search_chunked.add_argument("query", type=str, help="query to search")
    search_chunked.add_argument("--limit", type=int, default=5)

    
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed_text":
            embed_text(args.text)
        case "verify_embeddings":
            verify_embeddings()
        case "embedquery":
            embed_query_text(args.query)
        case "search":
            search(args.search, args.limit)
        case "chunk":
            chunk_command(args.text, args.chunk_size, args.overlap)
        case "semantic_chunk":
            semantic_chunk_command(args.text, args.max_chunk_size, args.overlap)
        case "embed_chunks":
            embed_chunks_command()
        case "search_chunked":
            search_chunked_command(args.query, args.limit)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()