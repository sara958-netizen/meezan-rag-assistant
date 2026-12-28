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
from sentence_transformers import CrossEncoder, SentenceTransformer

st.set_page_config(page_title="Meezan AI Knowledge Assistant", page_icon="💜", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #FFFFFF; color: #1E1B4B; }
    section[data-testid="stSidebar"] { background-color: #F5F3FF; border-right: 1px solid #DDD6FE; }
    .hero-box {
        background: linear-gradient(135deg, #6D28D9 0%, #4C1D95 100%);
        padding: 1.5rem 2rem; border-radius: 14px; color: white; margin-bottom: 1.2rem;
    }
    .hero-box h1 { color: white !important; margin: 0; font-size: 1.8rem; }
    .hero-box p { color: #EDE9FE; margin: 0.4rem 0 0 0; font-size: 0.95rem; }
    .stButton > button {
        background-color: #6D28D9; color: white; border-radius: 8px;
        border: none; font-weight: 600; transition: 0.2s;
    }
    .stButton > button:hover { background-color: #5B21B6; color: white; }
    div[data-testid="stMetric"] {
        background-color: #FAF5FF; border: 1px solid #E9D5FF;
        padding: 12px 16px; border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

DEMO_POLICIES = [
    ("HR_Leave_Policy_2026.txt", b"Meezan Bank Demo - HR Leave Policy 2026\nDepartment: HR\n1. Annual Leave Policy 2026: Permanent employees get 20 paid annual leaves per year. Apply 7 days in advance; approved by Line Manager and HR.\n2. Emergency Leave: Up to 3 days paid emergency leave for urgent family or medical emergencies. Department Head approval required within 24 hours.\n3. Sick Leave: 10 paid sick leaves per year. Medical certificate required if exceeding 2 consecutive days."),
    ("IT_Password_Security_Policy.txt", b"Meezan Bank Demo - IT Security & Password Policy\nDepartment: IT\n1. Password Reset: Employees who forget login credentials can reset via self-service portal or call IT Helpdesk at ext 4455. Passwords expire every 90 days.\n2. Device Policy: USB ports are disabled on office laptops; VPN is mandatory for remote access."),
    ("Admin_Attendance_Handbook.txt", b"Meezan Bank Demo - Admin & Attendance Handbook\nDepartment: Admin\n1. Office Hours: Standard working hours are 9:00 AM to 5:30 PM, Monday to Friday. Grace period is 15 minutes.\n2. Dress Code: Smart business attire Sunday-Thursday; smart casual on Fridays."),
]

@st.cache_resource
def load_models():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return embedder, reranker

def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", None)
    if not api_key:
        st.error("Missing GROQ_API_KEY in Streamlit Secrets.")
        st.stop()
    return Groq(api_key=api_key)

def detect_department(filename: str) -> str:
    name = filename.lower()
    if any(k in name for k in ["hr", "leave", "benefit", "payroll"]):
        return "HR"
    if any(k in name for k in ["it", "password", "email", "device", "security"]):
        return "IT"
    if any(k in name for k in ["admin", "handbook", "conduct", "attendance"]):
        return "Admin"
    return "General"

def extract_document(file_bytes: bytes, filename: str) -> list[dict]:
    ext = Path(filename).suffix.lower()
    dept = detect_department(filename)
    docs = []
    if ext == ".pdf":
        reader = PdfReader(BytesIO(file_bytes))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append({"filename": filename, "page": page_num, "department": dept, "text": text})
    elif ext == ".docx":
        doc = Document(BytesIO(file_bytes))
        text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        if text:
            docs.append({"filename": filename, "page": None, "department": dept, "text": text})
    elif ext in [".txt", ".md"]:
        text = file_bytes.decode("utf-8", errors="ignore").strip()
        if text:
            docs.append({"filename": filename, "page": None, "department": dept, "text": text})
    return docs

def load_from_google_drive(drive_url: str) -> list[tuple[str, bytes]]:
    supported = {".pdf", ".docx", ".txt", ".md"}
    loaded = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        if "/folders/" in drive_url:
            gdown.download_folder(url=drive_url, output=tmp_dir, quiet=True, use_cookies=False, remaining_ok=True)
        else:
            out = os.path.join(tmp_dir, "drive_doc")
            if not gdown.download(url=drive_url, output=out, quiet=True, fuzzy=True, use_cookies=False):
                raise ValueError("Unable to download. Set Drive link to 'Anyone with the link'.")
        for root, _, files in os.walk(tmp_dir):
            for f in files:
                if Path(f).suffix.lower() in supported:
                    with open(os.path.join(root, f), "rb") as fp:
                        loaded.append((f, fp.read()))
    return loaded

def chunk_documents(extracted_docs: list[dict], chunk_size: int = 550, overlap: int = 100) -> list[dict]:
    chunks = []
    for doc in extracted_docs:
        text, start = doc["text"], 0
        while start < len(text):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "filename": doc["filename"],
                    "page": doc["page"],
                    "department": doc["department"],
                    "text": piece,
                })
            start += max(1, chunk_size - overlap)
    return chunks

def build_faiss_index(chunks: list[dict], embedder: SentenceTransformer):
    vecs = embedder.encode([c["text"] for c in chunks], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index

STOPWORDS = {"the", "is", "at", "which", "on", "a", "an", "and", "or", "for", "to", "in", "of", "with", "can", "i", "my", "what", "how", "when", "where", "who", "are", "be", "this", "that", "it", "from", "by", "as"}

def keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower()) if w not in STOPWORDS and len(w) > 2}

def advanced_retrieve(query: str, chunks: list[dict], index, embedder, reranker, dept_filter: list[str], top_k: int = 3, sem_weight: float = 0.7) -> list[dict]:
    q_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_vec, len(chunks))
    sem_map = {int(i): float(max(0.0, s)) for s, i in zip(scores[0], indices[0]) if i != -1}

    q_kw = keywords(query)
    candidates = []
    for idx, ch in enumerate(chunks):
        if dept_filter and ch["department"] not in dept_filter:
            continue
        s_sc = sem_map.get(idx, 0.0)
        c_kw = keywords(ch["text"])
        k_sc = (len(q_kw & c_kw) / len(q_kw)) if q_kw else 0.0
        h_sc = (sem_weight * s_sc) + ((1 - sem_weight) * k_sc)
        if h_sc > 0:
            item = ch.copy()
            item["hybrid_score"] = round(h_sc, 3)
            candidates.append(item)

    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    shortlist = candidates[:max(top_k * 3, 6)]
    if not shortlist:
        return []

    pairs = [[query, c["text"]] for c in shortlist]
    rerank_scores = reranker.predict(pairs)
    for c, r_sc in zip(shortlist, rerank_scores):
        c["rerank_score"] = round(float(r_sc), 3)

    shortlist.sort(key=lambda x: x["rerank_score"], reverse=True)
    return shortlist[:top_k]

def generate_answer(query: str, sources: list[dict], model_name: str) -> str:
    client = get_groq_client()
    context = "\n\n---\n\n".join(
        f"[File: {s['filename']} | Dept: {s['department']} | Page: {s['page'] or 'N/A'}]\n{s['text']}"
        for s in sources
    )
    sys_msg = (
        "You are an Enterprise Knowledge Assistant. Answer the user's question ONLY using the provided context. "
        "If the answer is not in the context, state clearly: 'I could not find this information in the provided documents.' "
        "Do not invent rules, dates, or numbers."
    )
    res = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
        temperature=0.1,
    )
    return res.choices[0].message.content

for k, v in {"sig": None, "docs": [], "chunks": [], "index": None, "chat": [], "extra_files": []}.items():
    if k not in st.session_state:
        st.session_state[k] = v

embedder, reranker = load_models()

st.markdown("""
<div class="hero-box">
    <h1>💜 Meezan Enterprise AI Knowledge Assistant</h1>
    <p>Advanced Hybrid RAG • Metadata Filtering • Cross-Encoder Re-Ranking • Grounded Groq Answers</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("💜 Knowledge Controls")
    if st.button("⚡ Load Meezan Demo Policies", use_container_width=True):
        st.session_state.extra_files = DEMO_POLICIES
        st.rerun()

    model_choice = st.selectbox("Groq LLM Model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
    top_k = st.slider("Final Context Chunks", 1, 6, 3)
    sem_weight = st.slider("Semantic vs Keyword Weight", 0.0, 1.0, 0.7, 0.1)

    available_depts = sorted(set(c["department"] for c in st.session_state.chunks)) if st.session_state.chunks else []
    selected_depts = st.multiselect("Filter by Department", available_depts, default=available_depts)

    if st.session_state.chat:
        export_txt = "\n\n".join(f"Q: {x['q']}\nA: {x['a']}" for x in st.session_state.chat)
        st.download_button("📥 Export Chat History", export_txt, file_name="rag_chat_history.txt", use_container_width=True)

    if st.button("🗑️ Reset Workspace", use_container_width=True):
        for k in ["sig", "docs", "chunks", "index", "chat", "extra_files"]:
            st.session_state[k] = [] if isinstance(st.session_state[k], list) else None
        st.rerun()

c1, c2 = st.columns(2)
with c1:
    st.subheader("1️⃣ Upload Local Documents")
    uploads = st.file_uploader("PDF, DOCX, TXT, MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
with c2:
    st.subheader("2️⃣ Load Google Drive Link")
    gdrive_url = st.text_input("Paste public Drive file or folder URL")
    if st.button("Fetch from Drive"):
        if gdrive_url.strip():
            with st.spinner("Fetching Drive documents..."):
                try:
                    st.session_state.extra_files = load_from_google_drive(gdrive_url.strip())
                    st.success(f"Loaded {len(st.session_state.extra_files)} file(s).")
                except Exception as e:
                    st.error(f"Drive Error: {e}")

all_files = [(u.name, u.read()) for u in uploads] if uploads else []
all_files.extend(st.session_state.extra_files)

if all_files:
    sig = tuple((n, len(b)) for n, b in all_files)
    if st.session_state.sig != sig:
        with st.spinner("Building chunks & vector index..."):
            docs = []
            for name, raw in all_files:
                docs.extend(extract_document(raw, name))
            chunks = chunk_documents(docs)
            if chunks:
                st.session_state.docs = docs
                st.session_state.chunks = chunks
                st.session_state.index = build_faiss_index(chunks, embedder)
                st.session_state.sig = sig
                st.rerun()

if st.session_state.chunks:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", len(set(d["filename"] for d in st.session_state.docs)))
    m2.metric("Sections / Pages", len(st.session_state.docs))
    m3.metric("Indexed Chunks", len(st.session_state.chunks))
    m4.metric("Active Departments", len(selected_depts))

    with st.expander("📑 Inspect Extracted Knowledge Base"):
        for d in st.session_state.docs:
            st.markdown(f"**{d['filename']}** • Dept: `{d['department']}` • Page: `{d['page'] or 'Single'}`")
            st.caption(d["text"][:260] + ("..." if len(d["text"]) > 260 else ""))

    st.subheader("💬 Ask Your Knowledge Assistant")
    q_cols = st.columns(3)
    sample_qs = [
        "How many annual leaves can I take, and who approves them?",
        "I forgot my login credentials, how do I reset them?",
        "What is the car loan policy for employees?",
    ]
    clicked_q = None
    for col, sq in zip(q_cols, sample_qs):
        if col.button(sq, use_container_width=True):
            clicked_q = sq

    for item in st.session_state.chat:
        with st.chat_message("user"):
            st.write(item["q"])
        with st.chat_message("assistant"):
            st.write(item["a"])
            with st.expander("🔍 Re-Ranked Source Evidence"):
                for i, s in enumerate(item["src"], 1):
                    st.markdown(f"**{i}. {s['filename']}** | Dept: `{s['department']}` | Page: `{s['page'] or 'N/A'}` | Re-Rank: `{s['rerank_score']}` | Hybrid: `{s['hybrid_score']}`")
                    st.info(s["text"])

    typed_q = st.chat_input("Ask a question about your policies...")
    final_q = clicked_q or typed_q

    if final_q:
        with st.chat_message("user"):
            st.write(final_q)
        with st.spinner("Running Hybrid Search + Cross-Encoder Re-Ranking..."):
            hits = advanced_retrieve(final_q, st.session_state.chunks, st.session_state.index, embedder, reranker, selected_depts, top_k, sem_weight)
            ans = generate_answer(final_q, hits, model_choice) if hits else "No matching sections found in the selected departments."
        with st.chat_message("assistant"):
            st.write(ans)
            with st.expander("🔍 Re-Ranked Source Evidence", expanded=True):
                for i, s in enumerate(hits, 1):
                    st.markdown(f"**{i}. {s['filename']}** | Dept: `{s['department']}` | Page: `{s['page'] or 'N/A'}` | Re-Rank: `{s['rerank_score']}` | Hybrid: `{s['hybrid_score']}`")
                    st.info(s["text"])
        st.session_state.chat.append({"q": final_q, "a": ans, "src": hits})
else:
    st.info("👈 Click **'Load Meezan Demo Policies'** in the sidebar or upload your own files above to begin.")

