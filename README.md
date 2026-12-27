# AI Document Assistant (Hybrid RAG + Groq)

A clean, browser-first Retrieval-Augmented Generation (RAG) application built with Streamlit, Sentence Transformers, FAISS, and Groq. Upload local files or load documents directly from Google Drive and ask grounded questions with exact source citations.

## Features

- Multi-Format Extraction: Dedicated extractors for .pdf (with page numbers), .docx, .txt, and .md.
- Google Drive Integration: Load public Google Drive files or entire folders directly via link.
- Metadata-Preserving Chunking: Splits text into overlapping chunks while retaining filename and page metadata.
- Cached Embeddings & FAISS Index: Generates all-MiniLM-L6-v2 embeddings once per document set using st.session_state and @st.cache_resource.
- Hybrid Search: Combines dense FAISS semantic similarity with keyword overlap scoring to catch both meaning and exact terms.
- Grounded Groq Answers: Instructs the LLM to answer strictly from retrieved evidence and admit when information is missing.
- Transparent Source Citations: Displays the filename, page number, relevance scores, and exact retrieved text chunk under every answer.

## Setup & Installation

1. Install dependencies:
   pip install -r requirements.txt

2. Configure Groq API Key in Streamlit Secrets (.streamlit/secrets.toml or Streamlit Cloud App Settings -> Secrets):
   GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"

3. Run the app:
   streamlit run app.py

## Architecture Pipeline

Documents (Local / Google Drive) -> Text Extraction -> Overlapping Chunking -> Sentence Transformers Embeddings -> FAISS Index -> Hybrid Search (Semantic + Keyword) -> Groq LLM -> Grounded Answer + Sources
