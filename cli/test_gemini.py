import os
from dotenv import load_dotenv
from google import genai
import time

load_dotenv()
api_key = os.environ.get("KEY")
client = genai.Client(api_key=api_key)
model = "gemini-2.5-flash"

def enhance_llm(query, option):
    match option:
        case "spell":
            prompt = f"""Fix any spelling errors in this movie search query.

                Only correct obvious typos. Don't change correctly spelled words.

                Query: "{query}"

                If no errors, return the original query.
                Corrected:"""
            response = client.models.generate_content(model=model, contents=prompt)
            return response
        
        case "rewrite":
            prompt = f"""Rewrite this movie search query to be more specific and searchable.

                    Original: "{query}"

                    Consider:
                    - Common movie knowledge (famous actors, popular films)
                    - Genre conventions (horror = scary, animation = cartoon)
                    - Keep it concise (under 10 words)
                    - It should be a google style search query that's very specific
                    - Don't use boolean logic

                    Examples:

                    - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
                    - "movie about bear in london with marmalade" -> "Paddington London marmalade"
                    - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

                    Rewritten query:"""
            response = client.models.generate_content(model=model, contents=prompt)
            return response
        
        case "expand":
            prompt = f"""Expand this movie search query with related terms.

                    Add synonyms and related concepts that might appear in movie descriptions.
                    Keep expansions relevant and focused.
                    This will be appended to the original query.

                    Examples:

                    - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                    - "action movie with bear" -> "action thriller bear chase fight adventure"
                    - "comedy with bear" -> "comedy funny bear humor lighthearted"

                    Query: "{query}"
                    """
            response = client.models.generate_content(model=model, contents=prompt)
            return response

def rerank_llm(query, results, option):
    match option:
        case "individual":
            for doc in results:
                prompt = f"""Rate how well this movie matches the search query.

                    Query: "{query}"
                    Movie: {doc.get("title", "")} - {doc.get("document", "")}

                    Consider:
                    - Direct relevance to query
                    - User intent (what they're looking for)
                    - Content appropriateness

                    Rate 0-10 (10 = perfect match).
                    Give me ONLY the number in your response, no other text or explanation.

                    Score:"""
                try:
                    response = client.models.generate_content(model=model, contents=prompt)
                    doc["rerank_score"] = float(response.text.strip())
                    print(f"Scored '{doc.get('title', 'Unknown')}': {doc['rerank_score']}")  # Debug
                except Exception as e:
                    print(f"Error scoring document: {e}")
                    doc["rerank_score"] = 0.0  # Fallback score
                time.sleep(3)
            return results
        
        case "batch":
            prompt = f"""Rank these movies by relevance to the search query.

                    Query: "{query}"

                    Movies:
                    {results}

                    
                    DO NOT include any introductory setences OR any other text before the json list.
                    
                    Return ONLY the IDs in order of relevance (best match first). 
                    Return a valid JSON list, nothing else. For example:

                    [75, 12, 34, 2, 1]
                    """
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text

def evaluate_llm(query, results):
    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

                Query: "{query}"

                Results:
                {chr(10).join(results)}

                Scale:
                - 3: Highly relevant
                - 2: Relevant
                - 1: Marginally relevant
                - 0: Not relevant

                Do NOT give any numbers out than 0, 1, 2, or 3.

                Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else.
                Do not include any introductionary sentences or any text summarizing your thought process. Simply the json with the socres.
                For example:

                [2, 0, 3, 2, 0, 1]"""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text

def augment_llm(query, docs):
    prompt = prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.

                        Query: {query}

                        Documents:
                        {docs}

                        Provide a comprehensive answer that addresses the query:"""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text