import json

def load_movies():
    documents = []
    with open("data/movies.json") as f:
        movies = json.load(f)
        for movie in movies["movies"]:
            documents.append(movie)
    return documents