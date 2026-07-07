# Smart Media Recommendation System

## Project Description
This application is a cutting-edge, multimodal entertainment recommendation agent designed to provide highly contextual viewing suggestions for movies, TV series, and anime.

* **Problem Solved:** Traditional media recommendation platforms rely on static filters or basic genre matching, which often fail to capture nuanced user preferences or thematic similarities across different mediums (e.g., matching a movie taste to a specific anime style).
* **Target Audience:** Cinephiles, anime enthusiasts, and casual viewers looking for deeply tailored, data-driven viewing recommendations.
* **AI Integration:** The system dynamically bridges user intent (textual or visual) with real-time web data, optimizing the recommendation pipeline using advanced semantic retrieval and structured AI output.

---

## Core Capabilities
* **Conversational AI:** Powered by OpenAI's `gpt-4o-mini` to deliver expert, highly contextual analytical breakdowns explaining exactly why each recommendation perfectly aligns with the user's aesthetic preferences.
* **Multimodal Capability (Vision Input):** Utilizes `gpt-4o` to dynamically process uploaded movie poster or artwork images, automatically converting visual details into precise textual search queries.
* **Retrieval-Augmented Generation (RAG):** Integrates an ephemeral **ChromaDB** vector database. Real-time plot summaries and metadata fetched dynamically from official web sources (IMDb and MyAnimeList API formats) are embedded using `text-embedding-3-small` and utilized as grounding context to eliminate AI hallucinations.
* **Additional OpenAI Capability (Text-to-Speech):** Features real-time audio generation using the `tts-1` model (`alloy` voice profile), allowing users to audibly listen to their customized recommendation outputs.

---

## OpenAI APIs & Models Utilized
* **Responses API (Structured Outputs):** Enforces a reliable, strict JSON application schema utilizing `client.beta.chat.completions.parse` to bind the AI engine output to standard application objects.
* **Embeddings API:** `text-embedding-3-small` for semantic vector representations of real-time metadata.
* **Vision Input:** `gpt-4o` for processing, interpreting, and decoding graphic image parameters.
* **Audio API (TTS):** `tts-1` for generating lifelike audio narration of textual predictions.

---

## Installation & Setup Instructions

### Prerequisites
Make sure you have Python installed on your system.

### 1. Clone the repository and navigate to the project directory:
```bash
cd PATH_TO_YOUR_THE_FOLDER
```

### 2. Install all required dependencies:
```bash
pip install -r requirements.txt
```

### 3. Set API-key:
```bash
set OPENAI_API_KEY=your_actual_api_key_here
```
---

## Execution & Demo Instructions:
To launch the interactive Web user interface, execute the following command in your terminal:
```bash
python -m streamlit run app.py
```
