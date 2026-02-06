import argparse

from hybrid_search import normalize_command, hybrid_search_command, rrf_search_command

def main():
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    sub_parser = parser.add_subparsers(dest="command", help="Available commands")

    normalise_parser = sub_parser.add_parser("normalize", help="normalise scores with min max")
    normalise_parser.add_argument("scores", type=float, nargs="+", help="list of score to normalise")

    weighted_search_parser = sub_parser.add_parser("weighted-search", help="search using alpha for weight")
    weighted_search_parser.add_argument("query", type=str, help="query to search")
    weighted_search_parser.add_argument("--alpha", type=float, default=0.5, help="alpha number")
    weighted_search_parser.add_argument("--limit", type=int, default=5, help="limit return")

    rrf_search_parser = sub_parser.add_parser("rrf-search", help="ranked search")
    rrf_search_parser.add_argument("query", type=str, help="query to search")
    rrf_search_parser.add_argument("-k", type=int, default=60, help="weight")
    rrf_search_parser.add_argument("--limit", type=int, default=5)
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"])
    rrf_search_parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized = normalize_command(args.scores)
            for score in normalized:
                print(f"* {score:.4f}")
        case "weighted-search":
            result = hybrid_search_command(args.query, args.alpha, args.limit)
            for i, res in enumerate(result["results"], 1):
                print(f"{i}. {res['title']}")
                print(f"   Hybrid Score: {res['score']:.3f}")
                print(f"   BM25: {res['bm25_score']:.3f}, Semantic: {res['semantic_score']:.3f}")
                print(f"   {res['document'][:100]}...")
                print()
        case "rrf-search":
            result = rrf_search_command(args.query, args.k, args.limit, args.enhance, args.rerank_method, args.evaluate)
            for i, res in enumerate(result, 1):
                if args.rerank_method == "individual":
                    print(f"{i}. {res['title']}")
                    print(f"Rerank Score: {res["rerank_score"]:.3f}/10")
                    print(f"RRF Score: {res['rrf_score']:.3f}")
                    print(f"BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}")
                    print(f"{res['document']}")
                    print()
                elif args.rerank_method == "batch":
                    print(f"{i}. {res['title']}")
                    print(f"Rerank Rank: {i}")
                    print(f"RRF Score: {res['rrf_score']:.3f}")
                    print(f"BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}")
                    print(f"{res['document']["description"]}")
                    print()
                elif args.rerank_method == "cross_encoder":
                    print(f"{i}. {res['title']}")
                    print(f"Cross Encoder Score: {res["cross_encoder_score"]:.3f}")
                    print(f"RRF Score: {res['rrf_score']:.3f}")
                    print(f"BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}")
                    print(f"{res['document']["description"]}")
                    print()
                elif args.evaluate:
                    print(f"{i}. {res['title']}")
                    print(f"{i}. {res['title']}: {res["llm_eval"]}/3")
                else:
                    print(f"{i}. {res['title']}")
                    print(f"RRF Score: {res['rrf_score']:.3f}")
                    print(f"BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}")
                    print(f"{res['document']["description"]}")
                    print()
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
