import os
import re
import tempfile
from io import BytesIO
from pathlib import Path

import faiss
import gdown
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import CrossEncoder, SentenceTransformer

st.set_page_config(page_title="Meezan AI Knowledge Hub", page_icon="💜", layout="wide")

st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: #FFFFFF !important;
        color: #1E1B4B !important;
    }

    /* Force dark readable text on all Streamlit labels, markdown, inputs */
    p, span, label, div, h1, h2, h3, h4, li, .stMarkdown, .stCaption {
        color: #1E1B4B;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #F5F3FF 0%, #EDE9FE 100%) !important;
        border-right: 1px solid #DDD6FE;
    }

    .hero-banner {
        background: linear-gradient(120deg, #4C1D95 0%, #6D28D9 55%, #7C3AED 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 18px;
        box-shadow: 0 10px 25px -5px rgba(109, 40, 217, 0.25);
        margin-bottom: 1.5rem;
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        font-weight: 800 !important;
        font-size: 1.95rem !important;
        margin: 0 !important;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: #EDE9FE !important;
        font-size: 0.98rem !important;
        margin: 0.45rem 0 0 0 !important;
    }
    .badge-row {
        margin-top: 0.9rem;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill-badge {
        background: rgba(255, 255, 255, 0.16);
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .stButton > button {
        background: linear-gradient(135deg, #6D28D9 0%, #5B21B6 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1rem !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(109, 40, 217, 0.2);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(109, 40, 217, 0.32);
    }
    .stButton > button p {
        color: #FFFFFF !important;
    }

    div[data-testid="stMetric"] {
        background-color: #FAF5FF !important;
        border: 1px solid #DDD6FE !important;
        border-left: 4px solid #6D28D9 !important;
        padding: 14px 18px !important;
        border-radius: 12px !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #5B21B6 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #1E1B4B !important;
        font-weight: 800 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #F5F3FF;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        color: #4C1D95 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #6D28D9 !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #FFFFFF !important;
    }

    div[data-testid="stChatMessage"] {
        background-color: #FAF5FF !important;
        border: 1px solid #E9D5FF !important;
        border-radius: 14px !important;
        padding: 1rem !important;
        margin-bottom: 0.8rem !important;
    }
</style>
""", unsafe_allow_html=True)

DEMO_POLICIES = [
    ("HR_Leave_Policy_2026.txt", b"Meezan Bank Demo - HR Leave Policy 2026\nDepartment: HR\n1. Annual Leave Policy 2026: Permanent employees receive 20 paid annual leaves per calendar year. Requests must be submitted 7 days in advance and approved by the Line Manager and HR Department.\n2. Emergency Leave: Employees may request up to 3 days of paid emergency leave for urgent family circumstances or medical emergencies. Department Head approval is required within 24 hours.\n3. Sick Leave: Employees receive 10 paid sick leaves per year. A medical certificate is required if sick leave exceeds 2 consecutive days."),
    ("IT_Password_Security_Policy.txt", b"Meezan Bank Demo - IT Security & Password Policy\nDepartment: IT\n1. Password Reset Rules: Employees who forget login credentials must reset their password via the self-service IT portal or contact the IT Helpdesk at extension 4455. Passwords expire every 90 days.\n2. Device & VPN Policy: USB storage ports are disabled on bank laptops; corporate VPN is mandatory for remote access."),
    ("Admin_Attendance_Handbook.txt", b"Meezan Bank Demo - Admin & Employee Handbook\nDepartment: Admin\n1. Office Hours: Standard working hours are 9:00 AM to 5:30 PM, Monday to Friday, with a 15-minute morning grace period.\n2. Dress Code: Formal business attire is required Monday to Thursday; smart casual attire is permitted on Fridays."),
]

@st.cache_resource
def load_models():
    return SentenceTransformer("all-MiniLM-L6-v2"), CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", None)
    if not api_key:
        st.error("Missing GROQ_API_KEY in Streamlit Secrets.")
        st.stop()
    return Groq(api_key=api_key)

def detect_department(filename: str) -> str:
    n = filename.lower()
    if any(k in n for k in ["hr", "leave", "benefit", "payroll"]):
        return "HR"
    if any(k in n for k in ["it", "password", "email", "device", "security"]):
        return "IT"
    if any(k in n for k in ["admin", "handbook", "conduct", "attendance"]):
        return "Admin"
    return "General"

def extract_document(file_bytes: bytes, filename: str) -> list[dict]:
    ext = Path(filename).suffix.lower()
    dept = detect_department(filename)
    docs = []
    if ext == ".pdf":
        reader = PdfReader(BytesIO(file_bytes))
        for p_num, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                docs.append({"filename": filename, "page": p_num, "department": dept, "text": txt})
    elif ext == ".docx":
        doc = Document(BytesIO(file_bytes))
        txt = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        if txt:
            docs.append({"filename": filename, "page": None, "department": dept, "text": txt})
    elif ext in [".txt", ".md"]:
        txt = file_bytes.decode("utf-8", errors="ignore").strip()
        if txt:
            docs.append({"filename": filename, "page": None, "department": dept, "text": txt})
    return docs

def load_from_google_drive(drive_url: str) -> list[tuple[str, bytes]]:
    supported = {".pdf", ".docx", ".txt", ".md"}
    loaded = []
    with tempfile.TemporaryDirectory() as tmp:
        if "/folders/" in drive_url:
            gdown.download_folder(url=drive_url, output=tmp, quiet=True, use_cookies=False, remaining_ok=True)
        else:
            out = os.path.join(tmp, "drive_file")
            if not gdown.download(url=drive_url, output=out, quiet=True, fuzzy=True, use_cookies=False):
                raise ValueError("Download failed. Set Drive sharing to 'Anyone with the link'.")
        for root, _, files in os.walk(tmp):
            for f in files:
                if Path(f).suffix.lower() in supported:
                    with open(os.path.join(root, f), "rb") as fp:
                        loaded.append((f, fp.read()))
    return loaded

def chunk_documents(docs: list[dict], size: int = 550, overlap: int = 100) -> list[dict]:
    chunks = []
    for d in docs:
        t, i = d["text"], 0
        while i < len(t):
            piece = t[i:i + size].strip()
            if piece:
                chunks.append({"filename": d["filename"], "page": d["page"], "department": d["department"], "text": piece})
            i += max(1, size - overlap)
    return chunks

def build_faiss(chunks: list[dict], embedder: SentenceTransformer):
    vecs = embedder.encode([c["text"] for c in chunks], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    idx = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs)
    return idx

STOPWORDS = {"the", "is", "at", "which", "on", "a", "an", "and", "or", "for", "to", "in", "of", "with", "can", "i", "my", "what", "how", "when", "where", "who", "are", "be", "this", "that", "it", "from", "by", "as"}

def keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower()) if w not in STOPWORDS and len(w) > 2}

def retrieve_and_rerank(query: str, chunks: list[dict], index, embedder, reranker, depts: list[str], top_k: int, sem_w: float) -> list[dict]:
    q_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_vec, len(chunks))
    sem_map = {int(i): float(max(0.0, s)) for s, i in zip(scores[0], indices[0]) if i != -1}
    q_kw = keywords(query)

    candidates = []
    for idx, ch in enumerate(chunks):
        if depts and ch["department"] not in depts:
            continue
        s_sc = sem_map.get(idx, 0.0)
        c_kw = keywords(ch["text"])
        k_sc = (len(q_kw & c_kw) / len(q_kw)) if q_kw else 0.0
        h_sc = (sem_w * s_sc) + ((1 - sem_w) * k_sc)
        if h_sc > 0:
            item = ch.copy()
            item["hybrid_score"] = round(h_sc, 3)
            candidates.append(item)

    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    shortlist = candidates[:max(top_k * 3, 6)]
    if not shortlist:
        return []

    r_scores = reranker.predict([[query, c["text"]] for c in shortlist])
    for c, r in zip(shortlist, r_scores):
        c["rerank_score"] = round(float(r), 3)

    shortlist.sort(key=lambda x: x["rerank_score"], reverse=True)
    return shortlist[:top_k]

def ask_groq(query: str, sources: list[dict], model_name: str) -> str:
    client = get_groq_client()
    ctx = "\n\n---\n\n".join(f"[{s['filename']} | Dept: {s['department']} | Page: {s['page'] or 'N/A'}]\n{s['text']}" for s in sources)
    sys_prompt = (
        "You are an Enterprise Knowledge Assistant. Answer ONLY using the provided context. "
        "If the answer is not in the context, reply: 'I could not find this information in the provided documents.' "
        "Do not invent rules, dates, or policies."
    )
    res = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {query}"}],
        temperature=0.1,
    )
    return res.choices[0].message.content

for k, v in {"sig": None, "docs": [], "chunks": [], "index": None, "chat": [], "extra_files": []}.items():
    if k not in st.session_state:
        st.session_state[k] = v

embedder, reranker = load_models()

st.markdown("""
<div class="hero-banner">
    <h1>💜 Meezan Enterprise AI Knowledge Hub</h1>
    <p>Next-Generation Policy Search & Grounded Q&A Assistant</p>
    <div class="badge-row">
        <span class="pill-badge">⚡ Hybrid Semantic + Keyword</span>
        <span class="pill-badge">🎯 Cross-Encoder Re-Ranking</span>
        <span class="pill-badge">🏷️ Department Metadata Filter</span>
        <span class="pill-badge">🛡️ Strictly Grounded Groq LLM</span>
    </div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 💜 Quick Start")
    if st.button("⚡ Load Meezan Demo Policies", use_container_width=True):
        st.session_state.extra_files = DEMO_POLICIES
        st.rerun()

    st.divider()
    st.markdown("### 🎛️ Retrieval Controls")
    model_choice = st.selectbox("Groq LLM Model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
    top_k = st.slider("Top Context Chunks", 1, 6, 3)
    sem_w = st.slider("Semantic vs Keyword Balance", 0.0, 1.0, 0.7, 0.1)

    depts = sorted(set(c["department"] for c in st.session_state.chunks)) if st.session_state.chunks else []
    selected_depts = st.multiselect("Department Filter", depts, default=depts)

    st.divider()
    if st.session_state.chat:
        txt_log = "\n\n".join(f"Q: {x['q']}\nA: {x['a']}" for x in st.session_state.chat)
        st.download_button("📥 Download Chat Report", txt_log, file_name="meezan_rag_session.txt", use_container_width=True)

    if st.button("🗑️ Reset Workspace", use_container_width=True):
        for k in ["sig", "docs", "chunks", "index", "chat", "extra_files"]:
            st.session_state[k] = [] if isinstance(st.session_state[k], list) else None
        st.rerun()

tab_chat, tab_docs, tab_arch = st.tabs(["💬 Ask Assistant", "📂 Upload & Knowledge Base", "🧠 How Advanced RAG Works"])

with tab_docs:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Upload Local Policy Files")
        uploads = st.file_uploader("Supported: PDF, DOCX, TXT, MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    with col2:
        st.subheader("Import from Google Drive")
        gdrive_url = st.text_input("Public Google Drive File or Folder Link")
        if st.button("Fetch Drive Files"):
            if gdrive_url.strip():
                with st.spinner("Downloading from Google Drive..."):
                    try:
                        st.session_state.extra_files = load_from_google_drive(gdrive_url.strip())
                        st.success(f"Loaded {len(st.session_state.extra_files)} file(s)!")
                    except Exception as e:
                        st.error(f"Drive Error: {e}")

all_files = [(u.name, u.read()) for u in uploads] if uploads else []
all_files.extend(st.session_state.extra_files)

if all_files:
    sig = tuple((n, len(b)) for n, b in all_files)
    if st.session_state.sig != sig:
        with st.spinner("Extracting text, tagging metadata, and building FAISS index..."):
            docs = []
            for name, raw in all_files:
                docs.extend(extract_document(raw, name))
            chunks = chunk_documents(docs)
            if chunks:
                st.session_state.docs = docs
                st.session_state.chunks = chunks
                st.session_state.index = build_faiss(chunks, embedder)
                st.session_state.sig = sig
                st.rerun()

with tab_docs:
    if st.session_state.docs:
        st.divider()
        st.subheader("📑 Indexed Documents & Chunks")
        for d in st.session_state.docs:
            with st.expander(f"📄 {d['filename']} — Dept: {d['department']} | Page: {d['page'] or 'Single'}"):
                st.write(d["text"])

with tab_arch:
    st.subheader("End-to-End Enterprise RAG Pipeline")
    st.markdown("""
    1. **Multi-Format Extraction & Metadata Tagging:** Extracts clean text from PDF (page-by-page), DOCX, TXT, and MD files while tagging each chunk with `filename`, `page`, and `department`.
    2. **Overlapping Semantic Chunking:** Splits documents into 550-character windows with 100-character overlap so rules and conditions stay connected.
    3. **Two-Stage Hybrid Retrieval + Cross-Encoder Re-Ranking:** Combines FAISS dense vector similarity (`all-MiniLM-L6-v2`) with exact keyword scoring, then re-ranks candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
    4. **Grounded Context Engineering:** Passes only the top re-ranked chunks to Groq LLM with strict anti-hallucination instructions.
    """)

with tab_chat:
    if st.session_state.chunks:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Loaded Files", len(set(d["filename"] for d in st.session_state.docs)))
        m2.metric("Sections / Pages", len(st.session_state.docs))
        m3.metric("Vector Chunks", len(st.session_state.chunks))
        m4.metric("Active Depts", len(selected_depts))

        st.markdown("#### ✨ Try Sample Enterprise Questions")
        q_cols = st.columns(3)
        samples = [
            "How many annual leaves can I take, and who approves them?",
            "I forgot my login credentials, how do I reset them?",
            "What is the car loan policy for employees?",
        ]
        clicked_q = None
        for col, sq in zip(q_cols, samples):
            if col.button(sq, use_container_width=True):
                clicked_q = sq

        for item in st.session_state.chat:
            with st.chat_message("user"):
                st.write(item["q"])
            with st.chat_message("assistant"):
                st.write(item["a"])
                with st.expander("🔍 View Re-Ranked Evidence & Scores"):
                    for i, s in enumerate(item["src"], 1):
                        st.markdown(f"**{i}. {s['filename']}** • Dept: `{s['department']}` • Page: `{s['page'] or 'N/A'}` • Re-Rank: `{s['rerank_score']}` • Hybrid: `{s['hybrid_score']}`")
                        st.info(s["text"])

        typed_q = st.chat_input("Ask any policy question here...")
        final_q = clicked_q or typed_q

        if final_q:
            with st.chat_message("user"):
                st.write(final_q)
            with st.spinner("Searching & Re-Ranking evidence..."):
                hits = retrieve_and_rerank(final_q, st.session_state.chunks, st.session_state.index, embedder, reranker, selected_depts, top_k, sem_w)
                ans = ask_groq(final_q, hits, model_choice) if hits else "No matching sections found in the selected departments."
            with st.chat_message("assistant"):
                st.write(ans)
                with st.expander("🔍 View Re-Ranked Evidence & Scores", expanded=True):
                    for i, s in enumerate(hits, 1):
                        st.markdown(f"**{i}. {s['filename']}** • Dept: `{s['department']}` • Page: `{s['page'] or 'N/A'}` • Re-Rank: `{s['rerank_score']}` • Hybrid: `{s['hybrid_score']}`")
                        st.info(s["text"])
            st.session_state.chat.append({"q": final_q, "a": ans, "src": hits})
    else:
        st.info("👈 Click **'⚡ Load Meezan Demo Policies'** in the left sidebar or switch to the **'📂 Upload & Knowledge Base'** tab to add your documents.")
