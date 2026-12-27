import os
import re
import tempfile
from io import BytesIO
from pathlib import Path

import faiss
import gdown
import numpy as np
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="AI Document Assistant", page_icon="📄", layout="wide")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", None)
    if not api_key:
        st.error("Missing GROQ_API_KEY in Streamlit Secrets.")
        st.stop()
    return Groq(api_key=api_key)

def extract_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    pages = []
    reader = PdfReader(BytesIO(file_bytes))
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "filename": filename,
                "page": page_num,
                "text": text.strip(),
            })
    return pages

def extract_docx(file_bytes: bytes, filename: str) -> list[dict]:
    doc = Document(BytesIO(file_bytes))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    full_text = "\n".join(paragraphs)
    if not full_text:
        return []
    return [{
        "filename": filename,
        "page": None,
        "text": full_text,
    }]

def extract_txt_or_md(file_bytes: bytes, filename: str) -> list[dict]:
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    if not text:
        return []
    return [{
        "filename": filename,
        "page": None,
        "text": text,
    }]

def extract_document(file_bytes: bytes, filename: str) -> list[dict]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_pdf(file_bytes, filename)
    elif ext == ".docx":
        return extract_docx(file_bytes, filename)
    elif ext in [".txt", ".md"]:
        return extract_txt_or_md(file_bytes, filename)
    return []

def load_from_google_drive(drive_url: str) -> list[tuple[str, bytes]]:
    supported_exts = {".pdf", ".docx", ".txt", ".md"}
    loaded_files = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        if "/folders/" in drive_url:
            gdown.download_folder(
                url=drive_url,
                output=tmp_dir,
                quiet=True,
                use_cookies=False,
                remaining_ok=True,
            )
        else:
            output_path = os.path.join(tmp_dir, "downloaded_file")
            downloaded = gdown.download(
                url=drive_url,
                output=output_path,
                quiet=True,
                fuzzy=True,
                use_cookies=False,
            )
            if not downloaded:
                raise ValueError("Could not download file. Make sure sharing is set to Anyone with the link.")

        for root, _, files in os.walk(tmp_dir):
            for fname in files:
                ext = Path(fname).suffix.lower()
                if ext in supported_exts:
                    full_path = os.path.join(root, fname)
                    with open(full_path, "rb") as f:
                        loaded_files.append((fname, f.read()))

    return loaded_files

def chunk_documents(extracted_docs: list[dict], chunk_size: int = 600, overlap: int = 100) -> list[dict]:
    chunks = []
    for doc in extracted_docs:
        text = doc["text"]
        filename = doc["filename"]
        page = doc["page"]

        start = 0
        text_length = len(text)
        while start < text_length:
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "filename": filename,
                    "page": page,
                    "text": chunk_text,
                })
            start += max(1, chunk_size - overlap)
    return chunks

def build_faiss_index(chunks: list[dict], model: SentenceTransformer):
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index, embeddings

def semantic_search(query: str, index, model: SentenceTransformer, top_k: int) -> dict[int, float]:
    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_vec, top_k)

    results = {}
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results[int(idx)] = float(max(0.0, score))
    return results

STOPWORDS = {
    "the", "is", "at", "which", "on", "a", "an", "and", "or", "for", "to",
    "in", "of", "with", "can", "i", "my", "what", "how", "when", "where", "who",
    "are", "be", "this", "that", "it", "from", "by", "as", "about", "into"
}

def extract_keywords(text: str) -> set[str]:
    words = re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 2}

def keyword_search(query: str, chunks: list[dict]) -> dict[int, float]:
    query_keywords = extract_keywords(query)
    if not query_keywords:
        return {}

    scores = {}
    for idx, chunk in enumerate(chunks):
        chunk_words = extract_keywords(chunk["text"])
        matches = query_keywords.intersection(chunk_words)
        if matches:
            scores[idx] = len(matches) / len(query_keywords)
    return scores

def hybrid_search(
    query: str,
    chunks: list[dict],
    index,
    model: SentenceTransformer,
    top_k: int = 4,
    semantic_weight: float = 0.7,
) -> list[dict]:
    sem_scores = semantic_search(query, index, model, top_k=len(chunks))
    kw_scores = keyword_search(query, chunks)

    keyword_weight = 1.0 - semantic_weight
    combined = []

    for idx, chunk in enumerate(chunks):
        s_score = sem_scores.get(idx, 0.0)
        k_score = kw_scores.get(idx, 0.0)
        final_score = (semantic_weight * s_score) + (keyword_weight * k_score)

        if final_score > 0:
            item = chunk.copy()
            item["score"] = round(final_score, 4)
            item["semantic_score"] = round(s_score, 4)
            item["keyword_score"] = round(k_score, 4)
            combined.append(item)

    combined.sort(key=lambda x: x["score"], reverse=True)
    return combined[:top_k]

def generate_grounded_answer(query: str, retrieved_chunks: list[dict], model_name: str) -> str:
    client = get_groq_client()

    context_blocks = []
    for i, c in enumerate(retrieved_chunks, start=1):
        page_label = f"Page {c['page']}" if c["page"] is not None else "N/A"
        context_blocks.append(
            f"[Source {i} | File: {c['filename']} | Page: {page_label}]\n{c['text']}"
        )
    formatted_context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful AI Document Assistant. "
        "Answer the user's question ONLY using the provided context below. "
        "If the answer is not explicitly present in the provided context, clearly say: "
        "'I could not find this information in the provided documents.' "
        "Do not guess, assume, or use outside knowledge."
    )

    user_prompt = f"Context:\n{formatted_context}\n\nQuestion: {query}"

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content

def init_session_state():
    defaults = {
        "processed_signature": None,
        "extracted_docs": [],
        "chunks": [],
        "faiss_index": None,
        "chat_history": [],
        "gdrive_files": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()
embed_model = load_embedding_model()

st.title("📄 AI Document Assistant")
st.caption("Upload local files or load from Google Drive, then ask grounded questions using Hybrid Search + Groq.")

with st.sidebar:
    st.header("⚙️ Settings")
    model_choice = st.selectbox(
        "Groq Model",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
    )
    top_k = st.slider("Top Chunks to Retrieve", min_value=1, max_value=8, value=3)
    semantic_weight = st.slider("Semantic vs. Keyword Weight", 0.0, 1.0, 0.7, 0.1)

    if st.button("🗑️ Clear All Documents & Chat"):
        for key in ["processed_signature", "extracted_docs", "chunks", "faiss_index", "chat_history", "gdrive_files"]:
            st.session_state[key] = [] if isinstance(st.session_state[key], list) else None
        st.rerun()

col1, col2 = st.columns(2)

with col1:
    st.subheader("1️⃣ Upload Local Documents")
    uploaded_files = st.file_uploader(
        "Supported formats: PDF, DOCX, TXT, MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

with col2:
    st.subheader("2️⃣ Or Load from Google Drive")
    drive_link = st.text_input("Paste a public Google Drive file or folder link")
    if st.button("Load from Google Drive"):
        if not drive_link.strip():
            st.warning("Please paste a valid Google Drive link first.")
        else:
            with st.spinner("Downloading files from Google Drive..."):
                try:
                    fetched = load_from_google_drive(drive_link.strip())
                    if not fetched:
                        st.warning("No supported files (PDF, DOCX, TXT, MD) were found at that link.")
                    else:
                        st.session_state.gdrive_files = fetched
                        st.success(f"Loaded {len(fetched)} file(s) from Google Drive!")
                except Exception as e:
                    st.error(f"Google Drive error: {e}")

all_raw_files: list[tuple[str, bytes]] = []
if uploaded_files:
    for uf in uploaded_files:
        all_raw_files.append((uf.name, uf.read()))
if st.session_state.gdrive_files:
    all_raw_files.extend(st.session_state.gdrive_files)

if all_raw_files:
    current_signature = tuple((name, len(data)) for name, data in all_raw_files)

    if st.session_state.processed_signature != current_signature:
        with st.spinner("Extracting text, creating chunks, and building embeddings..."):
            extracted = []
            for fname, fbytes in all_raw_files:
                extracted.extend(extract_document(fbytes, fname))

            chunks = chunk_documents(extracted, chunk_size=600, overlap=100)

            if chunks:
                faiss_index, _ = build_faiss_index(chunks, embed_model)
                st.session_state.extracted_docs = extracted
                st.session_state.chunks = chunks
                st.session_state.faiss_index = faiss_index
                st.session_state.processed_signature = current_signature
            else:
                st.warning("No readable text could be extracted from the provided documents.")

if st.session_state.chunks:
    unique_files = sorted(set(d["filename"] for d in st.session_state.extracted_docs))
    m1, m2, m3 = st.columns(3)
    m1.metric("Loaded Files", len(unique_files))
    m2.metric("Extracted Sections / Pages", len(st.session_state.extracted_docs))
    m3.metric("Created Text Chunks", len(st.session_state.chunks))

    with st.expander("📑 View Extracted Document Details"):
        for doc in st.session_state.extracted_docs:
            page_info = f"Page {doc['page']}" if doc["page"] is not None else "Single Document"
            st.markdown(f"**{doc['filename']}** ({page_info}) — `{len(doc['text'])} characters`")
            st.text(doc["text"][:300] + ("..." if len(doc["text"]) > 300 else ""))
            st.divider()

    st.subheader("💬 Ask Questions About Your Documents")

    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])
            with st.expander("📚 Retrieved Sources"):
                for idx, src in enumerate(entry["sources"], start=1):
                    page_str = f"Page {src['page']}" if src["page"] is not None else "Page: N/A"
                    st.markdown(
                        f"**{idx}. {src['filename']}** | {page_str} | "
                        f"Hybrid Score: `{src['score']}` (Semantic: `{src['semantic_score']}`, Keyword: `{src['keyword_score']}`)"
                    )
                    st.info(src["text"])

    user_question = st.chat_input("Ask a question based on your uploaded documents...")

    if user_question:
        with st.chat_message("user"):
            st.write(user_question)

        with st.spinner("Searching documents and generating grounded answer..."):
            top_chunks = hybrid_search(
                query=user_question,
                chunks=st.session_state.chunks,
                index=st.session_state.faiss_index,
                model=embed_model,
                top_k=top_k,
                semantic_weight=semantic_weight,
            )

            if not top_chunks:
                answer = "I could not find relevant sections in the provided documents."
            else:
                answer = generate_grounded_answer(user_question, top_chunks, model_choice)

        with st.chat_message("assistant"):
            st.write(answer)
            with st.expander("📚 Retrieved Sources", expanded=True):
                for idx, src in enumerate(top_chunks, start=1):
                    page_str = f"Page {src['page']}" if src["page"] is not None else "Page: N/A"
                    st. markdown(
                        f"**{idx}. {src['filename']}** | {page_str} | "
                        f"Hybrid Score: `{src['score']}` (Semantic: `{src['semantic_score']}`, Keyword: `{src['keyword_score']}`)"
                    )
                    st.info(src["text"])

        st.session_state.chat_history.append({
            "question": user_question,
            "answer": answer,
            "sources": top_chunks,
        })
else:
    st.info("👆 Upload one or more documents or paste a public Google Drive link to get started.")
