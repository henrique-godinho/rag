import json
import string
from nltk.stem import PorterStemmer

def search_command(query):
    result = []
    with open('data/movies.json') as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            title_tokens = tokenization(movie["title"])
            query_tokens = tokenization(query)
            if has_matching_token(query_tokens, title_tokens):
                result.append(movie["title"])
    return result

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
    
    