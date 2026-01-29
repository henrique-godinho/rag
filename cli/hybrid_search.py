import os

from keyword_search import InvertedIndex
from semantic_search import ChunkedSemanticSearch
import json

class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists("cache/index.pkl"):
            self.idx.build()
            self.idx.save()
        
    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)
        
    def weighted_search(self, query, alpha, limit=5):
        big_limit = limit * 500
        bm25_search = self._bm25_search(query, big_limit)
        semantic_search = self.semantic_search.search_chunks(query, big_limit)
        bm25_scores = []
        for score in bm25_search.values():
            bm25_scores.append(score[1])
        
        normalized_bm25_scores = normalize_command(bm25_scores)

        combined = {}
        for i, (doc_id, (title, raw_score)) in enumerate(bm25_search.items()):
            norm = normalized_bm25_scores[i]
            combined[doc_id] = {
                    "title": title,
                    "bm25_score": norm,
                }
        semantic_scores = []
        for result in semantic_search:
            semantic_scores.append(result["score"])
        normalized_semantic_scores = normalize_command(semantic_scores)
        
        for i, result in enumerate(semantic_search):
            doc_id = result["id"]
            norm = normalized_semantic_scores[i]

            if doc_id not in combined:
                combined[doc_id] = {
                    "title": result["title"],
                    # you'll set bm25_score to 0.0 if there was no BM25 hit
                    "bm25_score": 0.0,
                }

            combined[doc_id]["semantic_score"] = norm
            combined[doc_id]["document"] = result["document"]
        
        results = []
        for doc_id, data in combined.items():
            bm25 = data.get("bm25_score", 0.0)
            semantic = data.get("semantic_score", 0.0)
            hybrid = alpha * bm25 + (1 - alpha) * semantic

            # build a result dict with id, title, document, and the three scores
            results.append({
                "id": doc_id,
                "title": data["title"],
                "document": data.get("document", ""),  # might not exist from BM25-only
                "score": hybrid,
                "bm25_score": bm25,
                "semantic_score": semantic,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]


        
    def rrf_search(self, query, k, limit=10):
        raise NotImplemented("RRF hybrid search is not implemented yet.")

def normalize_command(scores):
    if not scores:
        return
    min_score = min(scores)
    max_score = max(scores)
    
    if min_score == max_score:
        return [1.0] * len(scores)

    min_max = []
    for score in scores:
        min_max.append((score - min_score) / (max_score - min_score))
    return min_max


def hybrid_search_command(query, alpha, limit):
    documents = []
    with open("data/movies.json") as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            documents.append(movie)
    searcher = HybridSearch(documents)
    results = searcher.weighted_search(query, alpha, limit)
    return {
        "query": query,
        "alpha": alpha,
        "results": results,
    }

def hybrid_score(bm25_score, semantic_score, alpha=0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score