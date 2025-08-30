"""
StudyMate: Single-file Streamlit frontend (Python)
Features:
- Upload PDF(s)
- Extract text using PyMuPDF (fitz)
- Chunk text and create embeddings via OpenAI Embeddings
- In-memory FAISS similarity search
- Answer user questions by retrieving top-k chunks and calling OpenAI Chat for context-aware answers

Requirements:
pip install streamlit pymupdf openai faiss-cpu tqdm python-dotenv

Usage:
1. Save this file as StudyMate_streamlit_app.py
2. Set environment variable OPENAI_API_KEY (or create a .env with OPENAI_API_KEY=your_key)
3. Run: streamlit run StudyMate_streamlit_app.py

Notes:
- This is a self-contained *frontend* prototype. It uses OpenAI API for embeddings + chat. Keep your API key safe.
- For production, add rate-limiting, user auth, and persist the vector DB instead of in-memory FAISS.
"""

import os
import io
import tempfile
import pickle
from typing import List, Tuple

import streamlit as st
import fitz  # PyMuPDF
import numpy as np
from tqdm import tqdm

# openai lib
import openai

# faiss for similarity search (CPU)
import faiss
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

# ====== Configuration ======
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.warning("OPENAI_API_KEY is not set. Set it as an environment variable or in a .env file.")
openai.api_key = OPENAI_API_KEY

EMBEDDING_MODEL = "text-embedding-3-small"  # update if you want a different embedding model
CHAT_MODEL = "gpt-4o-mini"  # fallback chat model - change if necessary

CHUNK_SIZE = 800  # characters per chunk (tweak as needed)
CHUNK_OVERLAP = 200
TOP_K = 4  # number of similar chunks to retrieve

# ====== Utility functions ======

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extracts and concatenates text from a PDF bytes buffer using PyMuPDF."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    texts = []
    for page in doc:
        texts.append(page.get_text())
    return "\n\n".join(texts)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Splits large text into overlapping chunks."""
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if start >= length:
            break
    return chunks


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Call OpenAI embeddings API for a list of texts. Returns list of vectors."""
    if not texts:
        return []
    # The API allows batching; we'll send them in one call if small.
    resp = openai.Embedding.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
    embeddings = [item["embedding"] for item in resp["data"]]
    return embeddings


def build_faiss_index(embeddings: List[List[float]]) -> Tuple[faiss.IndexFlatL2, np.ndarray]:
    """Builds an in-memory FAISS index and returns index + numpy array of embeddings.
    For small prototypes this is fine. For large datasets use persistent vector DBs (e.g. Milvus, Pinecone).
    """
    if len(embeddings) == 0:
        dim = 0
        index = None
        arr = np.zeros((0,))
        return index, arr
    arr = np.array(embeddings).astype('float32')
    dim = arr.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(arr)
    return index, arr


def retrieve_similar_chunks(query: str, chunks: List[str], index: faiss.IndexFlatL2, arr: np.ndarray, top_k: int = TOP_K) -> List[Tuple[int, float]]:
    """Returns list of (chunk_index, distance) for top_k results."""
    q_emb = get_embeddings([query])[0]
    qv = np.array(q_emb, dtype='float32').reshape(1, -1)
    D, I = index.search(qv, top_k)
    results = []
    for idx, dist in zip(I[0], D[0]):
        if idx == -1:
            continue
        results.append((int(idx), float(dist)))
    return results


def make_prompt(question: str, retrieved_chunks: List[Tuple[int, float]], chunks: List[str]) -> str:
    """Composes a context prompt for the chat model using retrieved chunks."""
    context_parts = []
    for idx, dist in retrieved_chunks:
        context_parts.append(f"[Chunk {idx}]:\n{chunks[idx]}\n---\n")
    context = "\n".join(context_parts)
    prompt = (
        "You are StudyMate, an AI assistant that answers student questions based only on the provided PDF content. "
        "If the answer is not contained in the context, say 'I don't know based on the provided PDF.'\n\n"
        f"Context:\n{context}\n"
        f"Question: {question}\n"
        "Answer concisely and cite which chunk numbers you used (e.g., Chunk 2)."
    )
    return prompt


def answer_question(question: str, retrieved_chunks: List[Tuple[int, float]], chunks: List[str]) -> str:
    """Calls the chat completion API with the composed prompt and returns the assistant answer."""
    prompt = make_prompt(question, retrieved_chunks, chunks)
    messages = [
        {"role": "system", "content": "You are StudyMate, an assistant that uses the given context to answer questions."},
        {"role": "user", "content": prompt}
    ]
    resp = openai.ChatCompletion.create(
        model=CHAT_MODEL,
        messages=messages,
        max_tokens=512,
        temperature=0.1
    )
    text = resp['choices'][0]['message']['content'].strip()
    return text

# ====== Streamlit UI ======

st.set_page_config(page_title="StudyMate — PDF Q&A", layout="wide")
st.title("StudyMate — AI PDF Q&A (single-file prototype)")

with st.sidebar:
    st.header("Instructions")
    st.write("1. Upload a PDF.\n2. Wait for it to be processed.\n3. Ask questions about the PDF content.")
    st.write("Make sure OPENAI_API_KEY is set in your environment.")
    if OPENAI_API_KEY:
        st.success("OpenAI API key loaded")

# Upload
uploaded_files = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    progress_bar = st.progress(0)
    all_text = []
    for i, up in enumerate(uploaded_files):
        file_bytes = up.read()
        st.info(f"Extracting text from {up.name}...")
        text = extract_text_from_pdf(file_bytes)
        st.write(f"- {up.name}: {len(text)} characters extracted")
        all_text.append(text)
        progress_bar.progress(int(((i+1)/len(uploaded_files))*50))

    combined = "\n\n---\n\n".join(all_text)
    st.write("Chunking document...")
    chunks = chunk_text(combined)
    st.write(f"Created {len(chunks)} chunks (approx {CHUNK_SIZE} chars each)")
    progress_bar.progress(60)

    # Embeddings
    st.write("Creating embeddings (this uses OpenAI API and may cost tokens)...")
    with st.spinner("Generating embeddings..."):
        embeddings = []
        batch_size = 16
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            embs = get_embeddings(batch)
            embeddings.extend(embs)
            progress_bar.progress(60 + int(30 * (i/len(chunks))))

    index, arr = build_faiss_index(embeddings)
    progress_bar.progress(95)
    st.success("Document processed and indexed. Ask a question below.")

    # Question answering
    question = st.text_input("Ask a question about the uploaded PDF(s):")
    if st.button("Get Answer") and question.strip():
        if index is None:
            st.error("Index not built. Upload and process a PDF first.")
        else:
            with st.spinner("Retrieving relevant sections and asking the model..."):
                retrieved = retrieve_similar_chunks(question, chunks, index, arr, top_k=TOP_K)
                st.write("Top retrieved chunks (index, distance):", retrieved)
                answer = answer_question(question, retrieved, chunks)
                st.markdown("**Answer:**")
                st.write(answer)
                st.markdown("**Used chunks:**")
                for idx, dist in retrieved:
                    st.write(f"Chunk {idx} (distance: {dist:.4f}) — preview: {chunks[idx][:300].replace('\n',' ')}...")

    # Optional: export index to disk
    if st.button("Save index to disk (pickle)"):
        tmp = tempfile.gettempdir()
        outp = os.path.join(tmp, "studymate_index.pkl")
        payload = {
            'chunks': chunks,
            'embeddings': embeddings,
        }
        with open(outp, 'wb') as f:
            pickle.dump(payload, f)
        st.success(f"Saved index to {outp}")

else:
    st.info("Upload PDFs to start. Example: lecture notes, assignments, or textbooks.")

# Footer
st.markdown("---")
st.caption("Prototype — not production-ready. For help customizing this app for multiple users or persistence, ask me!")
