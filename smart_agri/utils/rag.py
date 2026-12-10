"""Light-weight Retrieval-Augmented Generation (RAG) over the markdown files in /knowledge.

Passages are indexed with TF-IDF (unigrams + bigrams) and retrieved by cosine similarity.
It needs no GPU and no model download. To upgrade: replace `TfidfVectorizer` with
sentence-transformers embeddings + a FAISS index (same `search()` interface).
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def _chunks(text: str, max_chars: int = 700) -> list[str]:
    """Split on blank lines and merge small paragraphs up to ~max_chars."""
    out, buf = [], ""
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if len(buf) + len(para) < max_chars:
            buf = f"{buf}\n\n{para}".strip()
        else:
            if buf:
                out.append(buf)
            buf = para
    if buf:
        out.append(buf)
    return out


class KnowledgeBase:
    def __init__(self, folder: Path = KNOWLEDGE_DIR):
        self.docs: list[dict] = []
        for f in sorted(Path(folder).glob("*.md")) + sorted(Path(folder).glob("*.txt")):
            for ch in _chunks(f.read_text(encoding="utf-8")):
                self.docs.append({"source": f.stem.replace("_", " ").title(), "text": ch})
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.matrix = self.vec.fit_transform([d["text"] for d in self.docs]) if self.docs else None

    def search(self, query: str, k: int = 4, min_score: float = 0.05) -> list[dict]:
        if self.matrix is None:
            return []
        scores = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [{**self.docs[i], "score": float(scores[i])} for i in order if scores[i] >= min_score]


@st.cache_resource(show_spinner=False)
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()
