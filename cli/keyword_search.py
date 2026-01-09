import json
import string
from nltk.stem import PorterStemmer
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
    
    def load(self):
        try:
            with open("cache/index.pkl", "rb") as f:
                index = pickle.load(f)
            with open("cache/docmap.pkl", "rb") as f:
                docmap = pickle.load(f)
        except:
            raise FileExistsError
        return index, docmap


def search_command(query):
    result = {}
    invidx = InvertedIndex()
    index, docmap = invidx.load()
    query_tokens = tokenization(query)
    for token in query_tokens:
        if token in index:
            doc_ids = index[token]
            if token not in result:
                result[token] = doc_ids

    for k, v in result.items():
        for item in v:
            print(f"id:{item} title:{docmap[item]['title']}")

def processed_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def tokenization(text):
    text = processed_text(text)
    tokens = text.split()
    tokens = remove_stop_words(tokens)
    stemmer = PorterStemmer()
    stemmed_tokens = []
    for token in tokens:
        stemmed_tokens.append(stemmer.stem(token))
    return stemmed_tokens

def has_matching_token(query_tokens, title_tokens):
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False

def remove_stop_words(tokens):
    with open("data/stopwords.txt") as f:
        stop_words = f.read().splitlines()

    filtered_tokens = []
    for token in tokens:
        if token not in stop_words:
            filtered_tokens.append(token)
    return filtered_tokens
    

