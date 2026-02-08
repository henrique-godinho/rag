import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import time

load_dotenv()
api_key = os.environ.get("KEY")
client = genai.Client(api_key=api_key)
model = "gemini-2.5-flash"


def get_response_from_llm(model, prompt):
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text

def enhance_llm(query, option):
    match option:
        case "spell":
            prompt = f"""Fix any spelling errors in this movie search query.

                Only correct obvious typos. Don't change correctly spelled words.

                Query: "{query}"

                If no errors, return the original query.
                Corrected:"""
            return get_response_from_llm(model, prompt)
        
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
            return get_response_from_llm(model, prompt)
        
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
            return get_response_from_llm(model, prompt)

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
            return get_response_from_llm(model, prompt)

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
    return get_response_from_llm(model, prompt)

def augment_llm(query, docs):
    prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.

                        Query: {query}

                        Documents:
                        {docs}

                        Provide a comprehensive answer that addresses the query:"""
    return get_response_from_llm(model, prompt)

def summarize_llm(query, results):
    prompt = f"""
            Provide information useful to this query by synthesizing information from multiple search results in detail.
            The goal is to provide comprehensive information so that users know what their options are.
            Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
            This should be tailored to Hoopla users. Hoopla is a movie streaming service.
            Query: {query}
            Search Results:
            {results}
            Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
            """
    return get_response_from_llm(model, prompt)

def citations_llm(query, documents):
    prompt = f"""Answer the question or provide information based on the provided documents.

            This should be tailored to Hoopla users. Hoopla is a movie streaming service.

            If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

            Query: {query}

            Documents:
            {documents}

            Instructions:
            - Provide a comprehensive answer that addresses the query
            - Cite sources using [1], [2], etc. format when referencing information
            - If sources disagree, mention the different viewpoints
            - If the answer isn't in the documents, say "I don't have enough information"
            - Be direct and informative

            Answer:"""
    return get_response_from_llm(model, prompt)

def question_llm(question, context):
    prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

            This should be tailored to Hoopla users. Hoopla is a movie streaming service.

            Question: {question}

            Documents:
            {context}

            Instructions:
            - Answer questions directly and concisely
            - Be casual and conversational
            - Don't be cringe or hype-y
            - Talk like a normal person would in a chat conversation

            Answer:"""
    return get_response_from_llm(model, prompt)

def describe_image_llm(img, mime, query):
    prompt = """Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
            - Synthesize visual and textual information
            - Focus on movie-specific details (actors, scenes, style, etc.)
            - Return only the rewritten query, without any additional commentary

            """
    parts = [
        prompt,
        types.Part.from_bytes(data=img, mime_type=mime),
        query.strip(),
    ]
    response = client.models.generate_content(model=model, contents=parts)
    return response