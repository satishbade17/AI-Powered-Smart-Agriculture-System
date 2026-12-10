import json
import numpy as np
import streamlit as st
from PIL import Image
from utils.ui import setup_page, hero, card, alert, need_model, ROOT
from utils import genai
from utils.db import log

setup_page("Disease Detection", "🍃")
hero("🍃 Plant Disease Detection", "Upload a clear photo of a single leaf. A MobileNetV2 CNN predicts the disease; GenAI explains the treatment.")

MP = ROOT / "models" / "disease_model.keras"
if not need_model(MP, "python training/train_disease.py --epochs 8   # needs data/plantvillage/<class>/*.jpg"):
    st.stop()


@st.cache_resource
def load_disease_model():
    import tensorflow as tf
    m = tf.keras.models.load_model(MP)
    names = json.loads((ROOT / "models" / "class_names.json").read_text())
    return m, names


model, names = load_disease_model()
size = model.input_shape[1]

up = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
cam = st.camera_input("...or take a photo") if st.toggle("Use camera") else None
file = up or cam
if file:
    img = Image.open(file).convert("RGB")
    c1, c2 = st.columns([1, 1.2])
    c1.image(img, caption="Uploaded leaf", use_container_width=True)
    arr = np.expand_dims(np.array(img.resize((size, size)), dtype="float32"), 0)
    p = model.predict(arr, verbose=0)[0]
    top = p.argsort()[::-1][:3]
    label, conf = names[top[0]], float(p[top[0]])
    pretty = label.replace("___", " - ").replace("_", " ")
    with c2:
        if "healthy" in label.lower():
            alert("ok", f"<b>{pretty}</b> ({conf:.0%} confident). The plant looks healthy.")
        else:
            alert("bad", f"<b>{pretty}</b> ({conf:.0%} confident)")
        if conf < .6:
            st.warning("Low confidence - retake the photo in good light with one leaf filling the frame.")
        st.write("Top 3 predictions:")
        for i in top:
            st.progress(float(p[i]), text=f'{names[i].replace("___", " - ").replace("_", " ")} - {p[i]:.0%}')
    log("disease", {"file": getattr(file, "name", "camera")}, f"{pretty} ({conf:.0%})")
    st.session_state["report_disease"] = {"Detected": pretty, "Confidence": f"{conf:.0%}"}
    if "healthy" not in label.lower():
        st.subheader("🤖 Treatment advice (GenAI)")
        with st.spinner("Generating advice..."):
            st.markdown(genai.disease_advice(pretty, language=st.session_state.get("lang", "English")))
