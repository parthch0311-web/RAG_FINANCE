import html
import os
import re

import streamlit as st
from dotenv import load_dotenv
from google import genai

from answer import answer
from retrieval import Retriever

load_dotenv()  # .env file se GEMINI_API_KEY padhta hai

st.set_page_config(page_title="Filings Q&A", page_icon="📈", layout="centered")

# ---------- Design: ink-blue ledger paper + highlighter amber ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root { --ink:#0E1A2B; --panel:#16263D; --line:#2A3E5C; --text:#E8EEF7; --muted:#9FB0C8; --amber:#FFC857; }

.stApp {
  background:
    radial-gradient(900px 420px at 50% -80px, #24436F 0%, transparent 70%),
    linear-gradient(rgba(159,176,200,.06) 1px, transparent 1px) 0 0 / 100% 32px,
    var(--ink);
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 4rem; }
.stApp, .stApp p, .stApp button, .stApp textarea { font-family: 'IBM Plex Sans', sans-serif; }

.hero h1 { font-family:'Newsreader', serif; font-weight:500; font-size:clamp(2.2rem,6vw,3.4rem);
           line-height:1.1; color:var(--text); margin:0 0 .6rem; padding:0; }
.hero p { color:var(--muted); font-size:1.05rem; margin-bottom:2rem; }

.stTextArea textarea { font-size:1.05rem; }
.stButton button { border-radius:10px; transition:border-color .15s; }
.stButton button[kind="secondary"] { background:transparent; border:1px solid var(--line);
           justify-content:flex-start; text-align:left; color:var(--muted); }
.stButton button[kind="secondary"]:hover { border-color:var(--amber); color:var(--text); }
.stButton button[kind="primary"] { color:var(--ink); font-weight:600; border:0; }

.st-key-answer_box { background:var(--panel); border-radius:14px; padding:1.4rem 1.6rem;
           border-top:3px solid var(--amber); line-height:1.7; }
.cite { display:inline-block; background:var(--amber); color:var(--ink); font-size:.72rem;
        font-weight:600; border-radius:4px; padding:0 .4em; margin:0 .1em; vertical-align:super; line-height:1.5; }
[data-testid="stExpander"] details { border:1px solid var(--line); border-radius:10px; }
.chunk { white-space:pre-wrap; color:var(--muted); font-size:.92rem; line-height:1.65;
         max-height:320px; overflow-y:auto; }
</style>
<div class="hero">
  <h1>Ask the filings</h1>
  <p>Answers from TCS and Reliance filings and earnings calls, with the source for every claim.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading search models. The first start takes a little longer.")
def load_backend():
    return Retriever(), genai.Client()


def safe(text):
    """HTML aur $ ko plain text banao (warna Streamlit $ ko maths samajhta hai)."""
    return html.escape(text, quote=False).replace("$", "&#36;")


def with_citation_chips(text):
    return re.sub(
        r"\[(\d+(?:\s*,\s*\d+)*)\]",
        lambda m: "".join(f'<span class="cite">{n.strip()}</span>' for n in m.group(1).split(",")),
        safe(text),
    )


if not os.getenv("GEMINI_API_KEY"):
    st.error("`GEMINI_API_KEY` is not set. Add it to a `.env` file or your terminal, then restart.")
    st.stop()

try:
    retriever, client = load_backend()
except SystemExit as e:
    st.error(f"Could not load the search index. {e}")
    st.stop()
except Exception as e:
    st.error(f"The app could not start: {e}")
    st.stop()


def use_example(text):
    st.session_state["question_input"] = text
    st.session_state.pop("result", None)


question = st.text_area(
    "Your question", key="question_input", height=100,
    placeholder="What did TCS management say about the deal pipeline in Q1 FY26?",
)
ask = st.button("Get answer", type="primary", width="stretch")

st.caption("Or try one of these")
for example in [
    "What did TCS management say about margins in Q1 FY26?",
    "How did Reliance Retail and Jio perform in Q1 FY26?",
    "Compare the demand outlook from TCS and Reliance.",
]:
    st.button(example, on_click=use_example, args=(example,), width="stretch")

if ask:
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("Type a question first, or pick an example.")
    else:
        with st.spinner("Searching the filings and writing your answer..."):
            try:
                st.session_state["result"] = answer(question, retriever, client)
            except Exception as e:
                st.error(f"Could not get an answer: {e}")

result = st.session_state.get("result")
if result:
    st.subheader("Answer")
    st.caption(result["question"])
    with st.container(key="answer_box"):
        st.markdown(with_citation_chips(result["answer"]), unsafe_allow_html=True)

    if result["sources"]:
        st.subheader("Sources")
        for n, (source, chunk) in enumerate(zip(result["sources"], result["contexts"]), 1):
            with st.expander(f"{n}. {source}"):
                body = safe(chunk).replace("\n", "<br>")
                st.markdown(f'<div class="chunk">{body}</div>', unsafe_allow_html=True)