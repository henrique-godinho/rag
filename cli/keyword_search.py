import json
import string
from nltk.stem import PorterStemmer
import pickle
from collections import Counter
import math

class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}
        self.term_frequency = {}

    def __add_document(self, doc_id, text):
        text = tokenization(text)
        for item in text:
            if item not in self.index:
                self.index[item] = set()
            self.index[item].add(doc_id)
        if doc_id not in self.term_frequency:
            self.term_frequency[doc_id] = Counter(text)

    def get_documents(self, term):
        docs_ids = self.index[term.lower()]
        return sorted(docs_ids)
    
    def get_tf(self, doc_id, term):
        tokens = tokenization(term)
        if len(tokens) > 1:
            raise Exception("More than 1 token")
        self.load()
        token = tokens[0]
        return self.term_frequency[doc_id][token]
    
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
        with open("cache/term_frequency.pkl", 'wb') as f:
            pickle.dump(self.term_frequency, f)
    
    def load(self):
        try:
            with open("cache/index.pkl", "rb") as f:
                self.index = pickle.load(f)
            with open("cache/docmap.pkl", "rb") as f:
                self.docmap = pickle.load(f)
            with open("cache/term_frequency.pkl", "rb") as f:
                self.term_frequency = pickle.load(f)
        except:
            raise FileExistsError
        
    def get_bm25_idf(self, term):
        self.load()
        tokens = tokenization(term)
        if len(tokens) != 1:
            raise Exception("invalid term length for bm25")
        token = tokens[0]
        bm25 = math.log((len(self.docmap) - len(self.index[token]) + 0.5) / (len(self.index[token]) + 0.5) +1)
        return bm25
        
    def idf(self, term):
        self.load()
        tokens = tokenization(term)
        if len(tokens) != 1:
            raise Exception("invalid term length")
        token = tokens[0]
        idf = math.log((len(self.docmap) + 1) / (len(self.index[token]) +1))
        return idf
    
    def get_bm25_tf(self, doc_id, term, k1=1.5):
        tf = self.get_tf(doc_id, term)
        bm25_tf = (tf * (k1 + 1)) / (tf + k1)
        return bm25_tf

def bm25_tf_command(doc_id, term, k1=1.5):
    invindex = InvertedIndex()
    return invindex.get_bm25_tf(doc_id, term, k1)


def bm25_idf_command(term):
    invindex = InvertedIndex()
    bm25 = invindex.get_bm25_idf(term)
    return bm25

def tfidf_command(term, doc_id):
    invindx = InvertedIndex()
    tf = invindx.get_tf(doc_id, term)
    idf = invindx.idf(term)
    return tf * idf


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
    

