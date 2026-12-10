"""GenAI layer: lightweight RAG (TF-IDF retrieval) + Claude for answers.

Set your key:  export ANTHROPIC_API_KEY=...   (or put it in .streamlit/secrets.toml)
Without a key the app still works: it shows the retrieved knowledge passages.
Add your own ICAR/FAO/state-agri-dept notes as .txt files in data/knowledge/.
"""
import os
from pathlib import Path
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB = Path(__file__).resolve().parent.parent / "data" / "knowledge"
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
SYSTEM = ("You are an expert agronomy assistant for Indian farmers. Give practical, safe, "
          "step-by-step advice. Use the provided context when relevant and say when you are unsure. "
          "Recommend consulting the local Krishi Vigyan Kendra / agriculture officer for pesticide doses. "
          "Reply in the language requested by the user.")


@st.cache_resource(show_spinner=False)
def _index():
    chunks = []
    for f in sorted(KB.glob("*.txt")):
        for para in f.read_text(encoding="utf-8").split("\n\n"):
            if len(para.strip()) > 40:
                chunks.append((f.stem, para.strip()))
    if not chunks:
        return None, None, []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform([c[1] for c in chunks])
    return vec, mat, chunks


def retrieve(query: str, k: int = 4):
    vec, mat, chunks = _index()
    if vec is None:
        return []
    sims = cosine_similarity(vec.transform([query]), mat).ravel()
    idx = sims.argsort()[::-1][:k]
    return [(chunks[i][0], chunks[i][1]) for i in idx if sims[i] > 0.05]


def _key():
    try:
        return st.secrets.get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    except Exception:
        return os.getenv("ANTHROPIC_API_KEY")


def ask(question: str, language: str = "English", history: list | None = None, extra_context: str = "") -> str:
    ctx = retrieve(question)
    context = "\n\n".join(f"[{s}] {t}" for s, t in ctx)
    key = _key()
    if not key:
        body = "\n\n".join(f"**{s}**: {t}" for s, t in ctx) or "No matching knowledge found."
        return ("_(No ANTHROPIC_API_KEY set - showing the most relevant knowledge-base passages.)_\n\n" + body)
    import anthropic
    client = anthropic.Anthropic(api_key=key)
    msgs = list(history or [])
    msgs.append({"role": "user", "content":
                 f"Language: {language}\n\nFarm context:\n{extra_context or 'n/a'}\n\n"
                 f"Knowledge base:\n{context or 'n/a'}\n\nQuestion: {question}"})
    r = client.messages.create(model=MODEL, max_tokens=900, system=SYSTEM, messages=msgs)
    return r.content[0].text


def disease_advice(disease: str, crop_hint: str = "", language: str = "English") -> str:
    q = (f"The plant disease detector found: '{disease}'. Explain the symptoms, causes, organic and chemical "
         f"treatment, and prevention in simple steps. {crop_hint}")
    return ask(q, language)
