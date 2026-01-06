import json
import string

def search_command(query):
    result = []
    with open('data/movies.json') as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            table = str.maketrans("", "", string.punctuation)
            title_tokens = tokennization(movie["title"])
            query_tokens = tokennization(query)
            if has_matching_token(query_tokens, title_tokens):
                result.append(movie["title"])
    return result

def processed_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def tokennization(text):
    text = processed_text(text)
    tokens = text.split()
    return tokens

def has_matching_token(query_tokens, title_tokens):
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False