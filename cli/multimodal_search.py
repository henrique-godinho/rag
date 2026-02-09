from PIL import Image
from sentence_transformers import SentenceTransformer
from semantic_search import cosine_similarity
from utils import load_movies

class MultimodalSearch:
    def __init__(self, documents, model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = []
        for doc in self.documents:
            self.texts.append(f"{doc['title']}: {doc['description']}")
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)
    
    def search_with_image(self, path):
        image_embedding = self.embed_image(path)
        results = []
        for i, doc in enumerate(self.documents):
            cs = cosine_similarity(self.text_embeddings[i], image_embedding)
            cs_trunc = int(cs * 1000) / 1000
            results.append({
                "id": doc["id"],
                "title": doc["title"],
                "description": doc["description"],
                "cosine": cs_trunc
            })
        results.sort(key=lambda x: x["cosine"], reverse=True)
        return results[:5]


    def embed_image(self, path):
        img = Image.open(path)
        embedding = self.model.encode([img])
        return embedding[0]

def image_search_command(path):
    documents = load_movies()
    ms = MultimodalSearch(documents)
    return ms.search_with_image(path)



def verify_image_embedding(path):
    mds = MultimodalSearch()
    embedding = mds.embed_image(path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")

