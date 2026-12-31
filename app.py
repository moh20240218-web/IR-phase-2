"""Streamlit interface: Phase 1 search plus the Phase 2 learned ranking."""
import html
import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

import ltr

ROOT = Path(__file__).resolve().parent
PHASE1 = "Phase 1 fusion ranking"
LEARNED = "Learned ranking"

st.set_page_config(page_title="arXiv Hybrid Search", page_icon="📚", layout="wide")


@st.cache_resource
def load():
    return ltr.Engine(ROOT), joblib.load(ROOT / "models" / "ltr_model.pkl")


def highlight(text, terms):
    """Escape the text and mark the query words."""
    safe = html.escape(text)
    if not terms:
        return safe
    pattern = r"\b(" + "|".join(map(re.escape, sorted(terms, key=len, reverse=True))) + r")\b"
    return re.sub(pattern, r"<mark>\1</mark>", safe, flags=re.IGNORECASE)


def single_method(engine, p, method):
    """BM25-only or dense-only ranking, with the Phase 1 phrase boost."""
    scores = np.array(p["sparse"] if method == "BM25" else p["dense"], dtype=float)
    for i, document in enumerate(engine.documents):
        scores[i] += sum(0.01 for x in p["phrases"] if x.lower() in document.lower())
    return np.argsort(scores)[::-1], scores


engine, ranker = load()

st.title("arXiv Research Paper Search")
st.write("Compare the Phase 1 ranking with the learning-to-rank model.")

query = st.text_input("Enter your search query:")
ranking = st.radio("Ranking:", [PHASE1, LEARNED], horizontal=True)
method = "Hybrid"
if ranking == PHASE1:
    method = st.selectbox("Phase 1 method:", ["Hybrid", "BM25", "Dense"])
else:
    st.caption(f"The model re-orders the top {ltr.CANDIDATES} Hybrid results.")

if query.strip():
    with st.spinner("Searching papers..."):
        p = engine.phase1(query)
        before = {int(i): n for n, i in enumerate(p["order"], start=1)}
        if ranking == LEARNED:
            order, scores, features = engine.learned(query, ranker)
        elif method == "Hybrid":
            order, scores = p["order"], p["rrf"]
        else:
            order, scores = single_method(engine, p, method)

    if p["text"] != query.strip().lower():
        st.info(f"Searched as: **{p['text']}**")
    terms = set(ltr.tokenize(p["text"])) - ltr.STOPWORDS

    st.subheader(f"Top 10 results: {ranking}")
    for rank, i in enumerate(order[:10], start=1):
        i = int(i)
        paper = engine.corpus.iloc[i]
        st.markdown(f"### {rank}. {highlight(paper['title'], terms)}", unsafe_allow_html=True)
        st.caption(f"{paper['subtopic']} · arXiv {paper['arxiv_id']} · score {float(scores[i]):.4f}")
        st.markdown(highlight(paper["abstract"][:300], terms) + "...", unsafe_allow_html=True)
        st.markdown(f"[Open paper on arXiv]({paper['link']})")
        if ranking == LEARNED:
            move = before[i] - rank
            change = f"up {move}" if move > 0 else f"down {-move}" if move < 0 else "no change"
            st.write(f"Phase 1 rank {before[i]} → learned rank {rank} ({change})")
            with st.expander("Why is it here? Ranking features"):
                st.dataframe(features.loc[i].astype(float).round(4).rename("value").to_frame())
        st.divider()
