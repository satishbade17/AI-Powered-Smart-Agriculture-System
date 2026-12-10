"""Model loading helpers. If a saved model is missing or incompatible, it is retrained
automatically on the bundled sample data so the app always starts."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def meta(name: str) -> dict:
    p = MODELS / f"{name}_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource(show_spinner="Loading crop model...")
def load_crop():
    path = MODELS / "crop_model.joblib"
    try:
        return joblib.load(path)
    except Exception:
        from training import train_crop

        train_crop.train(fast=True)
        return joblib.load(path)


@st.cache_resource(show_spinner="Loading yield model...")
def load_yield():
    path = MODELS / "yield_model.joblib"
    try:
        return joblib.load(path)
    except Exception:
        from training import train_yield

        train_yield.train(fast=True)
        return joblib.load(path)


def disease_ready() -> bool:
    return (MODELS / "disease_model.keras").exists() and (MODELS / "disease_classes.json").exists()
