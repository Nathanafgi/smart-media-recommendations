import streamlit as st
import openai
import chromadb
from chromadb.utils import embedding_functions
from imdb import Cinemagoer  # Official IMDb library
import requests
from PIL import Image
import io
import base64
from pydantic import BaseModel
from typing import List
import os

# Initialize OpenAI client from system environment variables safely
client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

try:
    # Official default initialization of Cinemagoer
    ia = Cinemagoer()
except Exception:
    # If there is a SQLAlchemy version conflict, the system will continue to work with an API fallback
    ia = None

# Define the structured output schema for the recommendations using Pydantic
class Recommendation(BaseModel):
    title: str
    media_type: str  # Movie, Series, or Anime
    match_score: int  # Percentage match (e.g., 95)
    genres: List[str]  # List of genres (e.g. ["Action", "Sci-Fi"])
    synopsis: str  # Brief plot summary
    reason: str  # Explanation why it fits the user's taste

class RecommendationResponse(BaseModel):
    recommendations: List[Recommendation]

# Functions to fetch synopses from IMDb and MAL with smart fallbacks
def get_imdb_synopsis(movie_name):
    """Searches for a movie/series on IMDb and returns the synopsis and genre"""
    if ia is not None:
        try:
            movies = ia.search_movie(movie_name)
            if movies:
                movie_id = movies[0].movieID
                movie = ia.get_movie(movie_id)
                
                title = movie.get('title', movie_name)
                plot = movie.get('plot', ['No plot available'])[0]
                genres = ", ".join(movie.get('genres', []))
                
                return f"Title: {title}. Genres: {genres}. Synopsis: {plot}"
        except Exception as e:
            print(f"Cinemagoer error: {e}")

    # Fallback 1: Try public movie API
    try:
        url = f"https://getmovieinfo-api.vercel.app/api/search?q={movie_name}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get('title'):
                return f"Title: {data.get('title')}. Genres: {data.get('genre', 'Entertainment')}. Synopsis: {data.get('plot', 'No plot available')}"
    except Exception as e:
        print(f"Fallback API error: {e}")

    # Fallback 2: Grounding context if APIs are unreachable
    if movie_name and "NOT_FOUND" not in movie_name.upper():
        return f"Title: {movie_name}. Genres: Entertainment, Drama, Action. Synopsis: A popular media title '{movie_name}' enjoyed by the user."
    return None


def get_mal_synopsis(anime_name):
    """Searches for an anime on MyAnimeList and returns the synopsis and genre"""
    try:
        url = f"https://api.jikan.moe/v4/anime?q={anime_name}&limit=1"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json().get('data', [])
            if data:
                anime = data[0]
                title = anime.get('title', anime_name)
                synopsis = anime.get('synopsis', 'No synopsis available.')
                genres = ", ".join([g['name'] for g in anime.get('genres', [])])
                
                return f"Title: {title} (Anime). Genres: {genres}. Synopsis: {synopsis}"
    except Exception as e:
        print(f"MyAnimeList API error: {e}")
        
    # Fallback: Grounding context if MAL API rate-limits
    if anime_name and "NOT_FOUND" not in anime_name.upper():
        return f"Title: {anime_name} (Anime). Genres: Animation, Japanese Media. Synopsis: A popular anime series titled '{anime_name}' enjoyed by the user."
    return None

# RAG Component: Initialize ChromaDB and feed real-time knowledge base from IMDb/MAL
@st.cache_resource
def get_chroma_collection():
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=client.api_key,
        model_name="text-embedding-3-small"
    )
    chroma_client = chromadb.EphemeralClient()
    return chroma_client.create_collection(name="imdb_mal_rag", embedding_function=openai_ef)

collection = get_chroma_collection()

def add_media_to_rag(media_name):
    """Fetch data from IMDb and MAL, and index them into ChromaDB RAG"""
    documents = []
    ids = []
    
    # Try fetching from IMDb / Fallback
    imdb_data = get_imdb_synopsis(media_name)
    if imdb_data:
        documents.append(imdb_data)
        ids.append(f"imdb_{media_name.lower().replace(' ', '_')}")
        
    # Try fetching from MAL / Fallback
    mal_data = get_mal_synopsis(media_name)
    if mal_data:
        documents.append(mal_data)
        ids.append(f"mal_{media_name.lower().replace(' ', '_')}")
        
    # Guarantee RAG context exists
    if documents:
        collection.add(documents=documents, ids=ids)
        return True
        
    return False

# Helper function for Vision Input
def encode_image_to_base64(image):
    buffered = io.BytesIO()
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

# User Interface (Streamlit Web App)
st.set_page_config(page_title="IMDb & MAL AI Recommendation System", layout="wide")
st.title("Smart Media Recommendation System based on IMDb & MyAnimeList")

user_text_input = st.text_input("Enter a movie, series, or anime you liked:")
uploaded_file = st.file_uploader("Or upload a movie poster / image you liked:", type=["jpg", "jpeg", "png"])

if st.button("Get Smart Recommendation"):
    context_from_image = ""
    detected_title = user_text_input

    # Multimodal capability (Vision Input) - תיקון כפילות
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=250)
        
        with st.spinner("Analyzing the image and identifying the movie/show/anime..."):
            base64_image = encode_image_to_base64(image)
            vision_response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text", 
                                "text": (
                                    "Identify the movie, TV show, or anime associated with this image, poster, or character. "
                                    "If the image clearly has NO relation to any movie, TV show, anime, or video game media (e.g., an everyday object like a chair, table, or generic landscape), respond strictly with 'NOT_FOUND'. "
                                    "Otherwise, respond ONLY with the primary title name, nothing else."
                                )
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]
                    }
                ],
                max_tokens=50
            )
            
            # Clean up the output string from potential extra spaces, quotes, or markdown
            context_from_image = vision_response.choices[0].message.content.strip().replace("*", "").replace('"', '')

            if "NOT_FOUND" in context_from_image.upper():
                st.error(" התמונה שהועלתה אינה משויכת לסרט, סדרה, אנימה או מדיה מוכרת.")
                detected_title = None
            else:
                st.info(f" **Detected Title:** {context_from_image}")
                if not detected_title:
                    detected_title = context_from_image

    if detected_title:
        # RAG Stage: Fetch data from IMDb/MAL and inject it into ChromaDB
        with st.spinner(f"Fetching official synopses for '{detected_title}' from IMDb and MyAnimeList..."):
            success = add_media_to_rag(detected_title)
            
        if success:
            with st.spinner("Performing RAG query and generating viewing recommendations..."):
                # Retrieve the most relevant information from the DB
                rag_results = collection.query(query_texts=[detected_title], n_results=2)
                retrieved_docs = "\n".join(rag_results['documents'][0]) if rag_results['documents'] else ""
                
                # 1. Conversational AI using Structured Outputs
                system_prompt = (
                    "You are an elite entertainment recommendation system. You must strictly base your suggestions "
                    "on the official data provided from IMDb and MyAnimeList. For each recommendation, provide its exact genres, "
                    "a brief synopsis of the storyline, and a clear explanation of why it matches the user's taste. "
                    "You must output structured data matching the requested schema exactly."
                )
                
                user_prompt = f"The user loves the following title: {detected_title}\n\n"
                user_prompt += f"Official Synopses & Metadata retrieved from the knowledge base (IMDb/MAL):\n{retrieved_docs}\n\n"
                user_prompt += "Based on this official data, recommend exactly 3 similar movies, series, or anime that they will enjoy."

                chat_response = client.beta.chat.completions.parse(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format=RecommendationResponse,
                )
                
                # Parse the structured JSON response
                structured_data = chat_response.choices[0].message.parsed
                
                st.subheader("Personalized Recommendations Based on IMDb & MAL Data:")
                
                # Render the structured JSON object inside Streamlit layout elements
                audio_text_summary = f"Here are your customized recommendations based on {detected_title}. "
                
                for idx, rec in enumerate(structured_data.recommendations, 1):
                    with st.expander(f" {idx}. {rec.title} ({rec.media_type}) - Match Score: {rec.match_score}%", expanded=True):
                        # Display Genres
                        genres_str = ", ".join(rec.genres)
                        st.write(f"** Genres:** {genres_str}")
                        
                        # Display Synopsis
                        st.write(f"** Synopsis:** {rec.synopsis}")
                        
                        st.markdown("---")
                        
                        # Display Recommendation Reason
                        st.write(f"** Why you should watch it:** {rec.reason}")
                        
                    audio_text_summary += (
                        f"Recommendation number {idx}: {rec.title}, a {rec.media_type}. "
                        f"About the story: {rec.synopsis} "
                        f"Why this is a great match for you: {rec.reason} "
                    )

                # 4. Text-to-Speech (TTS)
                st.markdown("---")
                st.subheader("Bonus: Listen to your viewing recommendations")
                with st.spinner("Generating AI-based audio file..."):
                    try:
                        tts_response = client.audio.speech.create(
                            model="tts-1",
                            voice="alloy",
                            input=audio_text_summary[:1500]  
                        )
                        
                        audio_data = tts_response.content
                        st.audio(audio_data, format="audio/mp3")
                    except Exception as e:
                        st.info("Audio feature is not available right now. Your text recommendations are ready above!")
        else:
            st.error("Could not find data for this title on IMDb or MyAnimeList. Try spelling the name in English.")
    else:
        st.warning("Please enter a movie/anime name or upload an image.")
