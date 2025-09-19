# app.py
"""
Financial Document Q&A Assistant
--------------------------------
Streamlit web app for uploading financial documents (PDF/Excel/CSV),
extracting text and tables, and enabling interactive Q&A
using local Ollama language models.

Features:
- Document upload & parsing
- Extraction of financial metrics (Revenue, Expenses, Profit, etc.)
- Semantic search with FAISS embeddings
- Conversational Q&A powered by Ollama
"""

import streamlit as st
import os
import io
import re
import json
import requests
from typing import List, Tuple, Dict, Any

import pdfplumber
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
import faiss
import pickle


# ---------- CONFIG ----------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # Pre-trained sentence-transformers model for embeddings
FAISS_INDEX_PATH = "faiss_index.bin"   # File path for saving FAISS index
DOC_STORE_PATH = "doc_texts.pkl"       # File path for saving processed text chunks
OLLAMA_URL_DEFAULT = "http://localhost:11434/api/generate"  # Default Ollama API endpoint


# ---------- HELPERS: TEXT EXTRACTION ----------
def extract_text_and_tables_from_pdf(file_bytes: bytes) -> Tuple[str, List[pd.DataFrame]]:
    """
    Extract plain text and tabular data from a PDF file.

    Args:
        file_bytes: Raw PDF file bytes.

    Returns:
        text: Combined text from all PDF pages.
        tables: List of DataFrames extracted from tables.
    """
    text_parts, tables = [], []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                # Extract text
                text_parts.append(page.extract_text() or "")

                # Try extracting tables
                try:
                    page_tables = page.extract_tables()
                    for t in page_tables:
                        if not t:
                            continue
                        df = pd.DataFrame(t[1:], columns=t[0]) if len(t) > 1 else None
                        if df is not None and df.shape[1] > 0:
                            tables.append(df)
                except Exception:
                    pass
    except Exception as e:
        st.error(f"Failed to read PDF: {e}")
    return "\n".join(text_parts), tables


def extract_text_and_tables_from_excel(file_bytes: bytes) -> Tuple[str, List[pd.DataFrame]]:
    """
    Extract text (stringified tables) and tabular data from an Excel file.

    Args:
        file_bytes: Raw Excel file bytes.

    Returns:
        text: Concatenated sheet content.
        tables: List of DataFrames from each sheet.
    """
    text_parts, tables = [], []
    try:
        xls = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, engine="openpyxl")
        for sheet_name, df in xls.items():
            if isinstance(df, pd.DataFrame):
                tables.append(df)
                text_parts.append(f"Sheet: {sheet_name}\n" + df.to_string(index=False))
    except Exception as e:
        st.error(f"Failed to read Excel file: {e}")
    return "\n".join(text_parts), tables


# ---------- HELPERS: TEXT CHUNKING ----------
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks (for embedding and retrieval).

    Args:
        text: Large text string to split.
        chunk_size: Number of tokens per chunk.
        overlap: Token overlap between consecutive chunks.

    Returns:
        List of text chunks.
    """
    if not text:
        return []
    tokens = text.split()
    chunks, i = [], 0
    while i < len(tokens):
        chunk = tokens[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks


# ---------- HELPERS: METRIC EXTRACTION ----------
NUMBER_RE = r'(?:\$|USD\s*)?[-+]?\d{1,3}(?:[,.\s]\d{3})*(?:[.,]\d+)?'

# List of key metrics to look for
FIN_METRICS = [
    "revenue", "total revenue", "net income", "profit", "gross profit",
    "operating income", "ebitda", "expenses", "total expenses",
    "assets", "total assets", "liabilities", "total liabilities", "cash flow"
]


def find_metrics_in_text(text: str) -> Dict[str, List[str]]:
    """
    Search for financial metrics in plain text using regex.

    Args:
        text: Document text.

    Returns:
        Dict of metric -> list of values found.
    """
    lower = text.lower()
    results = {}
    for metric in FIN_METRICS:
        pattern = rf'(.{{0,120}}{re.escape(metric)}.{{0,60}}({NUMBER_RE}))'
        matches = re.findall(pattern, lower, flags=re.IGNORECASE)
        if matches:
            nums = [num.strip() for _, num in matches]
            results[metric] = list(dict.fromkeys(nums))[:3]
    return results


def find_metrics_near_tables(tables: List[pd.DataFrame]) -> Dict[str, List[str]]:
    """
    Search for financial metrics inside tables.

    Args:
        tables: List of DataFrames extracted from document.

    Returns:
        Dict of metric -> list of values found in tables.
    """
    results = {}
    for df in tables:
        text = df.to_string().lower()
        found = find_metrics_in_text(text)
        for k, v in found.items():
            results.setdefault(k, []).extend(v)
    # Deduplicate values
    for k in list(results.keys()):
        results[k] = list(dict.fromkeys(results[k]))
    return results


# ---------- HELPERS: EMBEDDING + VECTORSTORE ----------
class LocalVectorStore:
    """
    Lightweight wrapper around FAISS + SentenceTransformers for semantic retrieval.
    """
    def __init__(self, model_name=EMBED_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.texts = []

    def build(self, texts: List[str]):
        """Build FAISS index from a list of text chunks."""
        if not texts:
            self.index, self.texts = None, []
            return
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # Normalize embeddings for cosine similarity
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product index
        self.index.add(embeddings)
        self.texts = texts

    def save(self, path_index=FAISS_INDEX_PATH, path_texts=DOC_STORE_PATH):
        """Save FAISS index and text chunks to disk."""
        if self.index is None:
            # Remove old files if index is empty
            if os.path.exists(path_index):
                os.remove(path_index)
            if os.path.exists(path_texts):
                os.remove(path_texts)
            return
        faiss.write_index(self.index, path_index)
        with open(path_texts, "wb") as f:
            pickle.dump(self.texts, f)

    def load(self, path_index=FAISS_INDEX_PATH, path_texts=DOC_STORE_PATH):
        """Load FAISS index and text chunks from disk (if available)."""
        if os.path.exists(path_index) and os.path.exists(path_texts):
            try:
                self.index = faiss.read_index(path_index)
                with open(path_texts, "rb") as f:
                    self.texts = pickle.load(f)
            except Exception as e:
                st.warning(f"Failed to load vector store: {e}")
                self.index, self.texts = None, []
        else:
            self.index, self.texts = None, []

    def similarity_search(self, query: str, top_k: int = 4) -> List[Tuple[str, float]]:
        """Return top_k most similar text chunks for a query."""
        if self.index is None or not self.texts:
            return []
        q_emb = self.model.encode([query], convert_to_numpy=True)
        q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-9)
        D, I = self.index.search(q_emb, top_k)
        return [(self.texts[idx], float(score)) for score, idx in zip(D[0], I[0]) if idx < len(self.texts)]


# ---------- HELPERS: OLLAMA QUERY ----------
def query_ollama(prompt: str, model: str = "gpt-4o-mini", ollama_url: str = OLLAMA_URL_DEFAULT, timeout: int = 15) -> str:
    """
    Query the local Ollama API with a prompt.

    Args:
        prompt: Input text prompt.
        model: Model name available in Ollama.
        ollama_url: API endpoint.
        timeout: Request timeout.

    Returns:
        Generated text from Ollama.
    """
    payload = {"model": model, "prompt": prompt, "max_new_tokens": 512, "temperature": 0.2}
    try:
        resp = requests.post(ollama_url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        # Handle different response formats
        if "content" in data: return data["content"]
        if "text" in data: return data["text"]
        if "generation" in data and "content" in data["generation"]: return data["generation"]["content"]
        if "result" in data: return str(data["result"])
        if "choices" in data and data["choices"]:
            return data["choices"][0].get("text") or data["choices"][0].get("message", {}).get("content", "")
        return json.dumps(data)  # fallback raw
    except Exception as e:
        raise RuntimeError(f"Ollama query failed: {e}")


# ---------- STREAMLIT APP ----------
st.set_page_config(page_title="Financial Document Q&A Assistant", layout="wide")
st.title(" Financial Document Q&A Assistant")

# --- Sidebar controls ---
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF / Excel / CSV files", accept_multiple_files=True, type=["pdf", "xlsx", "xls", "csv"]
    )

    st.markdown("---")
    st.header("Model / Retrieval Settings")
    use_ollama = st.checkbox("Use local Ollama (recommended)", value=True)
    ollama_model = st.text_input("Ollama model", value="gpt-4o-mini")
    ollama_url = st.text_input("Ollama API URL", value=OLLAMA_URL_DEFAULT)

    st.markdown("---")
    if st.button("Process & Index Documents"):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            st.info("Processing documents...")
            st.session_state['docs_texts'], st.session_state['tables'], st.session_state['metrics'] = [], [], {}
            all_text, all_tables = [], []

            # Parse each uploaded file
            for f in uploaded_files:
                b, name = f.read(), f.name.lower()
                if name.endswith(".pdf"):
                    t, tables = extract_text_and_tables_from_pdf(b)
                elif name.endswith((".xls", ".xlsx")):
                    t, tables = extract_text_and_tables_from_excel(b)
                elif name.endswith(".csv"):
                    try:
                        df = pd.read_csv(io.BytesIO(b))
                        tables, t = [df], df.to_string(index=False)
                    except Exception as e:
                        st.warning(f"Failed to parse CSV {f.name}: {e}")
                        t, tables = "", []
                else:
                    t, tables = "", []
                if t: all_text.append(f"--- FILE: {f.name} ---\n{t}")
                all_tables.extend(tables)

            # Prepare chunks for embeddings
            combined_text = "\n\n".join(all_text)
            chunks = chunk_text(combined_text)
            st.session_state['docs_texts'], st.session_state['tables'] = chunks, all_tables

            # Build vectorstore
            st.info("Building FAISS vector store...")
            vs = LocalVectorStore()
            vs.build(chunks)
            vs.save()
            st.session_state['vectorstore'] = vs

            # Extract financial metrics
            metrics_text = find_metrics_in_text(combined_text)
            metrics_table = find_metrics_near_tables(all_tables)
            merged_metrics = {**metrics_text}
            for k, v in metrics_table.items():
                merged_metrics.setdefault(k, []).extend(v)
            for k in merged_metrics:
                merged_metrics[k] = list(dict.fromkeys(merged_metrics[k]))
            st.session_state['metrics'] = merged_metrics

            st.success("Documents processed successfully! Ask your questions below.")


# --- Main content: Tables + Metrics preview ---
col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Extracted Tables")
    if st.session_state.get('tables'):
        for i, df in enumerate(st.session_state['tables'][:5]):
            st.write(f"Table {i+1} (shape {df.shape})")
            st.dataframe(df.head(10))
    else:
        st.info("No tables extracted yet.")

with col2:
    st.subheader("Extracted Financial Metrics")
    if st.session_state.get('metrics'):
        for k, v in st.session_state['metrics'].items():
            st.markdown(f"**{k.title()}**: {', '.join(v[:5])}")
    else:
        st.info("Metrics will appear after processing.")


# --- Chat interface ---
if 'history' not in st.session_state:
    st.session_state['history'] = []

st.markdown("---")
st.subheader("Ask questions about your financial documents")
question = st.text_input("Your question", key="user_question")


def compose_prompt(question: str, contexts: List[Tuple[str, float]]) -> str:
    """
    Build a prompt for Ollama with retrieved context.
    """
    header = "You are a financial assistant. Use ONLY the context provided below to answer."
    ctx_text = "\n\n".join([f"[CTX {i+1} | score={s:.2f}] {c[:800]}" for i, (c, s) in enumerate(contexts)])
    return f"{header}\n\nContext:\n{ctx_text}\n\nQuestion: {question}\nAnswer:"


if st.button("Send") and question:
    vs: LocalVectorStore = st.session_state.get('vectorstore', LocalVectorStore())
    if not vs.index: vs.load()
    contexts = vs.similarity_search(question, top_k=5) if vs.index else []

    if not contexts and st.session_state.get('metrics'):
        # Fallback to metrics if no context found
        metrics_summary = "\n".join([f"{k}: {', '.join(v)}" for k, v in st.session_state['metrics'].items()])
        contexts = [(metrics_summary, 1.0)]

    prompt = compose_prompt(question, contexts)
    try:
        assistant_reply = query_ollama(prompt, model=ollama_model, ollama_url=ollama_url) if use_ollama else str(contexts)
    except Exception as e:
        st.warning(f"Ollama failed: {e}. Showing retrieval context instead.")
        assistant_reply = str(contexts)

    st.session_state['history'].append(("user", question))
    st.session_state['history'].append(("assistant", assistant_reply))


# --- Display chat history ---
st.markdown("### Chat History")
for speaker, text in st.session_state['history'][-20:]:
    st.markdown(f"**{'You' if speaker == 'user' else 'Assistant'}:** {text}")


# --- Developer info ---
st.markdown("---")
with st.expander("Developer / Debug Info"):
    st.write("Chunks:", len(st.session_state.get('docs_texts', [])))
    st.write("Vectorstore loaded:", bool(st.session_state.get('vectorstore') and st.session_state['vectorstore'].index))
    st.write("Metrics keys:", list(st.session_state.get('metrics', {}).keys()))
