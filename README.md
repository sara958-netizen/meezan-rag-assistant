# Meezan Enterprise AI Knowledge Assistant (Advanced Hybrid RAG + Groq)

An enterprise-grade **Retrieval-Augmented Generation (RAG)** application built with **Streamlit**, **Sentence Transformers**, **FAISS**, **Cross-Encoder Re-Ranking**, and **Groq**. Upload local files, fetch documents from Google Drive, or load built-in demo policies to ask grounded questions with verified source citations.

## Key Features

- **Multi-Format Document Extraction:** Extracts text from `.pdf` (preserving page numbers), `.docx`, `.txt`, and `.md` files.
- **Automatic Department Metadata Tagging & Filtering:** Automatically tags chunks by department (`HR`, `IT`, `Admin`, `General`) and allows sidebar filtering before retrieval.
- **1-Click Meezan Demo Policies:** Includes built-in fictional HR, IT, and Admin policy documents for instant testing and demonstration.
- **Google Drive Integration:** Loads public Google Drive files or entire folders directly via URL.
- **Cached Embeddings & FAISS Vector Index:** Generates `all-MiniLM-L6-v2` embeddings once per document set using `st.session_state` and `@st.cache_resource`.
- **Two-Stage Retrieval (Hybrid Search + Cross-Encoder Re-Ranking):** Combines FAISS semantic similarity with keyword overlap scoring, then re-ranks top candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Strictly Grounded Groq LLM Answers:** Answers exclusively from retrieved evidence and clearly states when information is unavailable.
- **Source Evidence & Chat Export:** Displays filename, department, page number, hybrid score, re-rank score, and exact retrieved text under each answer, with 1-click `.txt` chat export.

## Setup & Installation

1. Install dependencies:
   pip install -r requirements.txt

2. Configure Groq API Key in Streamlit Secrets (.streamlit/secrets.toml or Streamlit Cloud App Settings -> Secrets):
   GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"

3. Run the application:
   streamlit run app.py

## Advanced RAG Architecture

Documents (Local / Google Drive / Built-in Demo) -> Text Extraction + Department Metadata -> Overlapping Chunking -> Sentence Transformers Embeddings -> FAISS Index -> Department Filter + Hybrid Search (Semantic + Keyword) -> Cross-Encoder Re-Ranking -> Top-K Grounded Context -> Groq LLM -> Answer + Evidence
