"""Shared UI helpers: CSS injection and small HTML components."""
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent


def setup_page(title: str, icon: str = "🌾"):
    st.set_page_config(page_title=f"{title} | Smart Agriculture", page_icon=icon, layout="wide")
    css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(title: str, body: str):
    st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def alert(kind: str, text: str):
    """kind: ok | warn | bad"""
    st.markdown(f'<div class="alert-{kind}">{text}</div>', unsafe_allow_html=True)


def need_model(path: Path, train_cmd: str) -> bool:
    """Show a friendly message and return False if the model file is missing."""
    if path.exists():
        return True
    st.warning(f"Model not found: `{path.name}`. Train it first with:")
    st.code(train_cmd, language="bash")
    return False
