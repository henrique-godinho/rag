import argparse
import json
from hybrid_search import rrf_search_command

def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    # run evaluation logic here
    with open("data/golden_dataset.json") as f:
        dataset = json.load(f)
    eval_results = []
    for case in dataset["test_cases"]:
        rrf = rrf_search_command(case["query"], 60 ,limit, "", "")
        retrieved = []
        for res in rrf:
            retrieved.append(res["title"])
        relevant_retrived = 0
        for title in retrieved:
            if title in case["relevant_docs"]:
                relevant_retrived += 1
        precision = relevant_retrived / len(retrieved)
        recall = relevant_retrived / len(case["relevant_docs"])
        f1 = 2 * (precision * recall) / (precision + recall)
        eval_results.append({
            "query": case["query"],
            "retrieved": retrieved,
            "relevant": case["relevant_docs"],
            "precision": precision,
            "recall": recall,
            "f1": f1
        })
    print(f"k={limit}")
    for res in eval_results:
        print(f"- Query: {res["query"]}")
        print(f"    - Precision@{limit}: {res["precision"]:.4f}")
        print(f"    - Recall@{limit}: {res["recall"]:.4f}")
        print(f"    - F1 Score: {res["f1"]:.4f}")
        print(f"    - Retrived: {res["retrieved"]}")
        print(f"    - Relevant: {res["relevant"]}")
        print()
    
if __name__ == "__main__":
    main()