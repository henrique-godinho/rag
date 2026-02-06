import os
from keyword_search import InvertedIndex
from semantic_search import ChunkedSemanticSearch
import json
from test_gemini import enhance_llm, rerank_llm, evaluate_llm
from sentence_transformers import CrossEncoder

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
                    "bm25_score": 0.0,
                }

            combined[doc_id]["semantic_score"] = norm
            combined[doc_id]["document"] = result["document"]
        
        results = []
        for doc_id, data in combined.items():
            bm25 = data.get("bm25_score", 0.0)
            semantic = data.get("semantic_score", 0.0)
            hybrid = alpha * bm25 + (1 - alpha) * semantic

            results.append({
                "id": doc_id,
                "title": data["title"],
                "document": data.get("document", ""),
                "score": hybrid,
                "bm25_score": bm25,
                "semantic_score": semantic,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]


        
    def rrf_search(self, query, k, limit=10):
        bm25_search = self._bm25_search(query, limit * 500)
        semantic_search = self.semantic_search.search_chunks(query, limit * 500)
        by_id = {}
        
        for rank, (doc_id, (title, score)) in enumerate(bm25_search.items(), start=1):
            found_document = None
            for doc in self.documents:
                if doc["id"] == doc_id:
                    found_document = doc
                    break
            if doc_id not in by_id:
                by_id[doc_id] = {
                    "title": title,
                    "document": found_document,
                    "bm25_rank": rank,
                    "semantic_rank": None,
                    "rrf_score": 0.0,
                }
            if by_id[doc_id]["bm25_rank"] is None:
                by_id[doc_id]["bm25_rank"] = rank
            by_id[doc_id]["rrf_score"] += rrf_score(rank, k)

        for rank, result in enumerate(semantic_search, start=1):
            doc_id = result["id"]
            title = result["title"]
            document = result["document"]
            if doc_id not in by_id:
                by_id[doc_id] = {
                    "title": title,
                    "document": document,
                    "bm25_rank": None,
                    "semantic_rank": rank,
                    "rrf_score": 0.0,
                }
            if by_id[doc_id]["semantic_rank"] is None:
                by_id[doc_id]["semantic_rank"] = rank
            by_id[doc_id]["rrf_score"] += rrf_score(rank, k)

        items = list(by_id.items())
        sorted_items = sorted(items, key=lambda x: x[1]["rrf_score"], reverse=True)
        search_results = []
        for doc_id, data in sorted_items:
            search_results.append({
                "id": doc_id,
                "title": data["title"],
                "document": data["document"],
                "rrf_score": data["rrf_score"],
                "bm25_rank": data["bm25_rank"],
                "semantic_rank": data["semantic_rank"],
            })
        return search_results[:limit]


def rrf_search_command(query, k, limit, enhance, rerank, evaluate):
    documents = []
    with open("data/movies.json") as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            documents.append(movie)
    hs = HybridSearch(documents)

    search_query = query
    if enhance:
        response = enhance_llm(query, enhance)
        print(f"Enhanced query ({enhance}): '{query}' -> '{response.text}'\n")
        print("-" * 30)
        search_query = response.text
    
    if rerank:
        match rerank:
            case "individual":
                results = hs.rrf_search(search_query, k, limit * 5)
                for res in results:
                    res["rerank_score"] = 0.0
                reranked_results = rerank_llm(search_query, results, rerank)
                reranked_results.sort(key=lambda x: x["rerank_score"], reverse=True)
                return reranked_results[:limit]
            case "batch":
                results = hs.rrf_search(search_query, k, limit * 5)
                batch = ""
                for res in results:
                    res["rerank_rank"] = limit + 1
                    batch += f"Title: {res["title"]} Id: {res["id"]}, description: {res["document"]["description"]}\n"
                reranked_results = json.loads(rerank_llm(query, batch, rerank))
                for res in results:
                    if res["id"] in reranked_results:
                        res["rerank_rank"] = reranked_results.index(res["id"]) + 1
                results.sort(key=lambda x: x["rerank_rank"], reverse=False)
                return results[:limit]
            case "cross_encoder":
                results = hs.rrf_search(query, k, limit * 5)
                pairs = []
                for res in results:
                    pairs.append([query, f"{res.get('title', '')} - {res.get('document', '')}"])
                    res["cross_encoder_score"] = 0.0
                cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
                scores = cross_encoder.predict(pairs)
                for i, res in enumerate(results):
                    res["cross_encoder_score"] = scores[i]
                results.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
                return results[:limit]
    if evaluate:
        results = hs.rrf_search(search_query, k, limit)
        formatted_results = []
        for res in results:
            formatted_results.append(
                f'title: {res["title"]} id: {res["id"]}, description: {res["document"]["description"]}'
            )
        
        llm_eval = json.loads(evaluate_llm(search_query, formatted_results))
        if len(llm_eval) != len(results):
            raise ValueError("LLM returned wrong number of scores")
        for i, res in enumerate(results):
            res["llm_eval"] = llm_eval[i]
        
        return results

                     
    results = hs.rrf_search(search_query, k, limit)

    return results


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

def rrf_score(rank, k=60):
    return 1 / (k + rank)