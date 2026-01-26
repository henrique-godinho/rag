from sentence_transformers import SentenceTransformer
import numpy as np
import os
import json
import re

class SemanticSearch:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}
    
    def generate_embedding(self, text):
        if text == "" or text == " ":
            raise ValueError("input is empty")
        embedding = self.model.encode([text])
        return embedding[0]

    def build_embeddings(self, documents):
        self.documents = documents
        movie_list = []
        for doc in documents:
            self.document_map[doc["id"]] = doc
            movie_list.append(f"{doc['title']}: {doc['description']}")
        self.embeddings = self.model.encode(movie_list, show_progress_bar=True)
        with open("cache/movie_embeddings.npy", "wb") as f:
            np.save(f, self.embeddings)
        return self.embeddings
    
    def load_or_create_embeddings(self, documents):
        self.documents = documents
        for doc in documents:
            self.document_map[doc["id"]] = doc
        if os.path.exists("cache/movie_embeddings.npy"):
            with open("cache/movie_embeddings.npy", "rb") as f:
                self.embeddings = np.load(f)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        else:
            return self.build_embeddings(documents)
        
    def search(self, query, limit):
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call 'load_or_create_embeddings' first")
        embedding = self.generate_embedding(query)
        similarity_score = []
        result = []
        for i in range(len(self.embeddings)):
            score = cosine_similarity(embedding, self.embeddings[i])
            similarity_score.append((score, self.documents[i]))
        similarity_score.sort(key=lambda pair: pair[0], reverse=True)
        for item in similarity_score:
            result.append({"score": item[0], "title": item[1]["title"], "description": item[1]["description"]})
        return result[:limit]


def semantic_chunk(text, max_chunk_size, overlap):
    strip_text = text.strip()
    if strip_text == "":
        return []
    chunks = re.split(r"(?<=[.!?])\s+", strip_text)
    result = []
    while len(chunks) > overlap:
        string = " ".join(chunks[:max_chunk_size])
        result.append(string)
        del chunks[:max_chunk_size - overlap]
    if len(chunks) > 0:
        string = " ".join(chunks[:])
        result.append(string)
    return result

def semantic_chunk_command(text, max_chunk_size, overlap):
    result = semantic_chunk(text, max_chunk_size, overlap)
    print(f"Semantically chunking {len(text)} characters")
    for i in range(len(result)):
        print(f"{i + 1}. {result[i]}")    


def chunk_command(text, chunk_size, overlap):
    chunk = text.split()
    result = []

    while len(chunk) > overlap:
        string = " ".join(chunk[:chunk_size])
        result.append(string)
        del chunk[:chunk_size - overlap]
    print(f"Chunking {len(text)} characters")
    for i in range(len(result)):
        print(f"{i + 1}. {result[i]}")
    


def search(query, limit=5):
    ss = verify_embeddings()
    result = ss.search(query, limit)
    for i in range(len(result)):
        print(f"{i + 1}. {result[i]["title"]} ({result[i]["score"]})")
        print(f"{result[i]["description"]}")

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def embed_query_text(query):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")


def verify_embeddings():
    ss = SemanticSearch()
    documents = []
    with open("data/movies.json") as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            documents.append(movie)
    embeddings = ss.load_or_create_embeddings(documents)
    print(f"Number of docs: {len(documents)}")
    print(f"Embedding shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")
    return ss


def embed_text(text):
    ss = SemanticSearch()
    et = ss.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {et[:3]}")
    print(f"Dimensions: {et.shape[0]}")


def verify_model():
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequene length: {semantic_search.model.max_seq_length}")


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {}

        chunks = []
        metadata = []

        for movie_idx, doc in enumerate(documents):
            self.document_map[doc["id"]] = doc

            if not doc["description"]:
                continue
            doc_chunks = semantic_chunk(doc["description"], 4, 1)

            total_chunks = len(doc_chunks)

            for chunk_idx, chunk in enumerate(doc_chunks):
                chunks.append(chunk)
                metadata.append({
                    "movie_idx": movie_idx,
                    "chunk_idx": chunk_idx,
                    "total_chunks": total_chunks,
                })
        self.chunk_embeddings = self.model.encode(chunks)
        self.chunk_metadata = metadata
        np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)
        with open("cache/chunk_metadata.json", "w") as f:
            json.dump({"chunks": self.chunk_metadata, "total_chunks": len(chunks)}, f, indent=2)
        
        return self.chunk_embeddings
    
    def load_or_create_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {}
        for doc in documents:
            self.document_map[doc["id"]] = doc
        if os.path.exists("cache/chunk_embeddings.npy") and os.path.exists("cache/chunk_metadata.json"):
            self.chunk_embeddings = np.load("cache/chunk_embeddings.npy")
            with open("cache/chunk_metadata.json") as f:
                data = json.load(f)
                self.chunk_metadata = data["chunks"]
            return self.chunk_embeddings
        else:
            return self.build_chunk_embeddings(documents)
        
    def search_chunks(self, query, limit):
        query_embedding = self.generate_embedding(query)
        chunk_scores = []
        for chunk_idx, item in enumerate(self.chunk_embeddings):
            cosine = cosine_similarity(item, query_embedding)
            metadata = self.chunk_metadata[chunk_idx]
            movie_idx = metadata["movie_idx"]
            chunk_scores.append({
                "chunk_idx": chunk_idx,
                "movie_idx": movie_idx,
                "score": cosine
            })
        movie_scores = {}
        for chunk in chunk_scores:
            movie_idx = chunk["movie_idx"]
            score = chunk["score"]

            if movie_idx not in movie_scores or score > movie_scores[movie_idx]:
                movie_scores[movie_idx] = score
            
        sorted_movies = sorted(
            movie_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        top_movies = sorted_movies[:limit]
        results = []
        for movie_idx, score in top_movies:
            doc = self.documents[movie_idx]
            results.append({
                "id": doc["id"],
                "title": doc["title"],
                "document": doc["description"][:100],
                "score": round(score, 4),
                "metadata": doc.get("metadata") or {}
            })
        return results



def embed_chunks_command():
    documents = []
    with open("data/movies.json") as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            documents.append(movie)
    css = ChunkedSemanticSearch()
    embeddings = css.load_or_create_chunk_embeddings(documents)
    print(f"Generated {len(embeddings)} chunked embeddings")

def search_chunked_command(query, limit):
    documents = []
    with open("data/movies.json") as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            documents.append(movie)
    css = ChunkedSemanticSearch()
    css.load_or_create_chunk_embeddings(documents)
    results = css.search_chunks(query, limit)
    for i, movie in enumerate(results):
        print(f"\n{i}. {movie["title"]} (score: {movie["score"]:.4f})")
        print(f"     {movie["document"]}...")
