import streamlit as st
from utils.ui import setup_page, hero
from utils import genai

setup_page("AI Assistant", "🤖")
hero("🤖 AI Farming Assistant", "Ask in English, Hindi or Marathi. Answers use a farming knowledge base (RAG) + Claude.")

lang = st.sidebar.selectbox("Answer language", ["English", "Hindi", "Marathi"],
                            index=["English", "Hindi", "Marathi"].index(st.session_state.get("lang", "English")))
ctx = ""
if st.session_state.get("last_crop"):
    ctx += f"Recommended crop: {st.session_state['last_crop']}. "
if st.session_state.get("report_location"):
    ctx += f"Location: {st.session_state['report_location']}. "

if "chat" not in st.session_state:
    st.session_state.chat = []
for m in st.session_state.chat:
    st.chat_message(m["role"]).markdown(m["content"])

examples = ["How much water does wheat need?", "How do I control whitefly in cotton?", "What is PM-KISAN?"]
cols = st.columns(len(examples))
picked = None
for c, e in zip(cols, examples):
    if c.button(e):
        picked = e

q = st.chat_input("Ask a farming question...") or picked
if q:
    st.chat_message("user").markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            hist = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[-6:]]
            ans = genai.ask(q, lang, hist, ctx)
        st.markdown(ans)
    st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]

if st.sidebar.button("Clear chat"):
    st.session_state.chat = []
    st.rerun()
