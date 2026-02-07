from utils import load_movies
from hybrid_search import HybridSearch
from test_gemini import augment_llm

def rag(query):
    documents = load_movies()
    hs = HybridSearch(documents)
    results = hs.rrf_search(query, 60, limit=5)
    docs = []
    for res in results:
        docs.append(res["document"])
    rag_response = augment_llm(query, docs)
    return results, rag_response