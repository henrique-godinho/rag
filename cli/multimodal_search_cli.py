import argparse

from multimodal_search import verify_image_embedding, image_search_command

def main():
    parser = argparse.ArgumentParser(description="multimodal search")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_image_embedding_parser = subparsers.add_parser("verify_image_embedding", 
    help="very image dimensions")

    verify_image_embedding_parser.add_argument("path", type=str, help="image path")

    image_search = subparsers.add_parser("image_search", help="search with image")
    image_search.add_argument("path", type=str, help="image path")

    args = parser.parse_args()

    match args.command:
        case "verify_image_embedding":
            verify_image_embedding(args.path)
        case "image_search":
            results = image_search_command(args.path)
            for i, res in enumerate(results, start=1):
                print(f'{i}. {res["title"]} (similarity: {res["cosine"]:.3f})')
                print(f'{res["description"][:200]}...')
    
if __name__ == "__main__":
    main()
