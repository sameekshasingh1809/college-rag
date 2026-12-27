"""Chat-style web page. Run with: streamlit run app.py"""
import json
from pathlib import Path
import streamlit as st
from rag import answer

st.set_page_config(page_title="Campus Q&A", page_icon="🎓")
st.title("🎓 Campus Q&A")
st.caption("Answers from college documents, with sources. Verify important dates and rules.")

if "messages" not in st.session_state:    # survives reruns of the script
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    chunks = json.loads(Path("chunks.json").read_text(encoding="utf-8"))
    for name in sorted({c["source"] for c in chunks}):
        st.write("•", name)
    st.header("Try asking")
    examples = ["What is the minimum attendance required?",
                "What is the late fee for paying on July 15?",
                "What is taught in Soft Computing?"]
    clicked = None
    for example in examples:
        if st.button(example):
            clicked = example
    if st.button("Clear chat"):
        st.session_state.messages = []


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        for n, h in enumerate(message.get("hits", []), start=1):
            with st.expander(f'[{n}] {h["source"]}, page {h["page"]} (score {h["score"]:.2f})'):
                st.text(h["text"])


for message in st.session_state.messages:
    show(message)

question = st.chat_input("Ask about your college documents") or clicked
if question:
    user = {"role": "user", "text": question}
    st.session_state.messages.append(user)
    show(user)
    try:
        with st.spinner("Searching the documents..."):
            text, hits = answer(question)
    except Exception as error:
        print("Error:", error)          # details go to the server log only
        text, hits = "Sorry, I couldn't answer just now. Please try again in a minute.", []
    reply = {"role": "assistant", "text": text, "hits": hits}
    st.session_state.messages.append(reply)
    show(reply)
