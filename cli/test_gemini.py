import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.environ.get("KEY")
client = genai.Client(api_key=api_key)

def enhance_llm(query, option):
    match option:
        case "spell":
            prompt = f"""Fix any spelling errors in this movie search query.

                Only correct obvious typos. Don't change correctly spelled words.

                Query: "{query}"

                If no errors, return the original query.
                Corrected:"""
            response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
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
            response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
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
            response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return response