from utils import load_movies
from hybrid_search import HybridSearch
from test_gemini import augment_llm, summarize_llm, citations_llm, question_llm

K = 60

def rag(query):
    documents = load_movies()
    hs = HybridSearch(documents)
    results = hs.rrf_search(query, K, limit=5)
    docs = []
    for res in results:
        docs.append(res["document"])
    rag_response = augment_llm(query, docs)
    return results, rag_response

def summarize(query, limit):
    documents = load_movies()
    hs = HybridSearch(documents)
    results = hs.rrf_search(query, K, limit)
    summarize_response = summarize_llm(query, results)
    return results, summarize_response

def citations(query, limit):
    documents = load_movies()
    hs = HybridSearch(documents)
    results = hs.rrf_search(query, K, limit)
    docs = []
    for res in results:
        docs.append(res["document"])
    citations_response = citations_llm(query, docs)
    return results, citations_response

def question(question, limit):
    documents = load_movies()
    hs = HybridSearch(documents)
    results = hs.rrf_search(question, K, limit)
    docs = []
    for res in results:
        docs.append(res["document"])
    answer = question_llm(question, docs)
    return results, answer
    