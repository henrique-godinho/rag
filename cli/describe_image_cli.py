import argparse
import mimetypes

from test_gemini import describe_image_llm

def main():
    parser =argparse.ArgumentParser(description="Get image desription from LLM")
    subparser = parser.add_subparsers(dest="command", help="Available commands")

    parser.add_argument("--image", type=str, help="image file path")
    parser.add_argument("--query", type=str, help="query to be described")

    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    with open(args.image, "rb") as f:
        image = f.read()
    response = describe_image_llm(image, mime, args.query)
    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")

if __name__ == "__main__":
    main()

