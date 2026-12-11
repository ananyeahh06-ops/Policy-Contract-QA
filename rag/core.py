"""Ingestion, retrieval and grounded answer generation."""
import os, re, pickle
import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_WORDS = 350     # ~500 tokens
OVERLAP_WORDS = 60
TOP_K = 4
MIN_SCORE = 0.30      # below this -> "not found" without calling the LLM (tune it!)
STORE_PATH = "index_store/index.pkl"

_model = None
def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")  # local, free
    return _model

# ---------- ingestion ----------
def parse_pdf(file):
    """Return [(page_number, text)]. `file` = path or file-like object."""
    reader = PdfReader(file)
    pages = []
    for i, p in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", p.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages

def chunk_pages(pages, doc_name):
    chunks, step = [], CHUNK_WORDS - OVERLAP_WORDS
    for page, text in pages:
        words = text.split()
        for start in range(0, max(len(words), 1), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            if len(piece.split()) < 15 and start > 0:
                continue  # skip tiny tail
            chunks.append({"doc": doc_name, "page": page, "text": piece})
            if start + CHUNK_WORDS >= len(words):
                break
    return chunks

class Index:
    def __init__(self):
        self.chunks, self.emb = [], np.zeros((0, 384), dtype="float32")

    def add_pdf(self, file, doc_name):
        self.remove_doc(doc_name)
        chunks = chunk_pages(parse_pdf(file), doc_name)
        if not chunks:
            raise ValueError("No text found (scanned PDF? needs OCR).")
        emb = get_model().encode([c["text"] for c in chunks],
                                 normalize_embeddings=True).astype("float32")
        self.chunks += chunks
        self.emb = np.vstack([self.emb, emb])
        return len(chunks)

    def remove_doc(self, doc_name):
        keep = [i for i, c in enumerate(self.chunks) if c["doc"] != doc_name]
        self.chunks = [self.chunks[i] for i in keep]
        self.emb = self.emb[keep] if keep else np.zeros((0, 384), dtype="float32")

    def docs(self):
        return sorted({c["doc"] for c in self.chunks})

    def search(self, query, k=TOP_K):
        if not self.chunks:
            return []
        q = get_model().encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]

    def save(self, path=STORE_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump((self.chunks, self.emb), f)

    @classmethod
    def load(cls, path=STORE_PATH):
        idx = cls()
        if os.path.exists(path):
            with open(path, "rb") as f:
                idx.chunks, idx.emb = pickle.load(f)
        return idx

# ---------- generation ----------
PROMPT = """You are a policy and contract assistant. Answer the question using ONLY the numbered passages below.
Rules:
- If the passages do not clearly contain the answer, reply with exactly: NOT_FOUND
- Never use outside knowledge. Never guess.
- Keep the answer short and cite the passage numbers you used like [1] or [2].

Passages:
{context}

Question: {question}
Answer:"""

def call_llm(prompt):
    from google import genai

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text.strip()

NOT_FOUND = {"found": False, "answer": "Not found in document", "sources": []}

def answer(index, question):
    hits = index.search(question)
    if not hits or hits[0]["score"] < MIN_SCORE:
        return {**NOT_FOUND, "top_score": hits[0]["score"] if hits else 0.0}
    context = "\n\n".join(f"[{i}] (page {h['page']}) {h['text']}" for i, h in enumerate(hits, 1))
    out = call_llm(PROMPT.format(context=context, question=question))
    if "NOT_FOUND" in out.upper().replace(" ", "_"):
        return {**NOT_FOUND, "top_score": hits[0]["score"]}
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", out) if 0 < int(n) <= len(hits)})
    sources = [hits[n - 1] for n in cited] or hits[:1]
    return {"found": True, "answer": out, "sources": sources, "top_score": hits[0]["score"]}
