import keyword_search
from keyword_search import tokenization
import json
import pickle

class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}

    def __add_document(self, doc_id, text):
        text = tokenization(text)
        for item in text:
            if item not in self.index:
                self.index[item] = set()
            self.index[item].add(doc_id)
    
    def get_documents(self, term):
        docs_ids = self.index[term.lower()]
        return sorted(docs_ids)
    
    def build(self):
        with open("data/movies.json") as f:
            movies = json.load(f)
            for movie in movies["movies"]:
                self.docmap[movie["id"]] = movie
                text = f"{movie["title"]} {movie["description"]}"
                self.__add_document(movie["id"], text)
    
    def save(self):
        with open("cache/index.pkl", 'wb') as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", 'wb') as f:
            pickle.dump(self.docmap, f)
