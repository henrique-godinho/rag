import argparse

from hybrid_search import normalize_command

def main():
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    sub_parser = parser.add_subparsers(dest="command", help="Available commands")

    normalise_parser = sub_parser.add_parser("normalize", help="normalise scores with min max")
    normalise_parser.add_argument("scores", type=float, nargs="+", help="list of score to normalise")

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized = normalize_command(args.scores)
            for score in normalized:
                print(f"* {score:.4f}")
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
