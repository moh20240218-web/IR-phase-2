
"""Shared code: Phase 1 ranking, ranking features and learned re-ranking."""
from pathlib import Path
import json, pickle, re
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
from textblob import TextBlob

ABBREVIATIONS = {"ai": "artificial intelligence", "cv": "computer vision",
                 "cnn": "convolutional neural network", "gan": "generative adversarial network",
                 "vit": "vision transformer", "yolo": "you only look once"}
STOPWORDS = set("a an and are by can for from how in is of on only that the to using when were with".split())
CANDIDATES = 20   # re-order the Phase 1 top 20: all of them are judged, so the comparison is fair
FEATURES = ["bm25", "bm25_norm", "dense", "rrf", "bm25_rr", "dense_rr", "title_overlap",
            "abstract_overlap", "title_match", "phrase_match", "subtopic_match",
            "query_length", "log_doc_length", "length_ratio"]

def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

def process_query(query):
    phrases = re.findall(r'"([^"]+)"', query)
    words = [ABBREVIATIONS.get(w, w) for w in query.lower().split()]
    return str(TextBlob(" ".join(words)).correct()), phrases

class Engine:
    def __init__(self, root):
        root = Path(root)
        first = lambda *names: next((root / n for n in names if (root / n).exists()), None)
        self.corpus = pd.read_csv(first("data/corpus.csv", "corpus.csv"), dtype={"arxiv_id": str})
        with open(root / "models/bm25_model.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.embeddings = np.load(root / "models/document_embeddings.npy")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        docs = first("data/documents.json", "documents.json")
        if docs:
            self.documents = json.loads(docs.read_text(encoding="utf-8"))
        else:
            self.documents = (self.corpus.title + " " + self.corpus.abstract).tolist()
        self.title_terms = [set(tokenize(t)) for t in self.corpus.title]
        self.abstract_terms = [set(tokenize(t)) for t in self.corpus.abstract]

    def phase1(self, query):
        text, phrases = process_query(query)
        sparse = self.bm25.get_scores(tokenize(text))
        dense = self.embeddings @ self.model.encode([text], normalize_embeddings=True)[0]
        n = len(sparse)
        fused, rr = np.zeros(n), []
        for s in (sparse, dense):
            order = np.argsort(s)[::-1]
            fused[order] += 1 / (60 + np.arange(1, n + 1))
            r = np.zeros(n); r[order] = 1 / np.arange(1, n + 1); rr.append(r)
        for i, d in enumerate(self.documents):
            fused[i] += sum(0.01 for p in phrases if p.lower() in d.lower())
        return dict(text=text, phrases=phrases, sparse=sparse, dense=dense, rrf=fused,
                    rr=rr, order=np.argsort(fused)[::-1])

    def features(self, p, ids):
        terms = set(tokenize(p["text"])) - STOPWORDS or set(tokenize(p["text"]))
        size = max(len(terms), 1)
        top = max(p["sparse"].max(), 1e-9)
        rows = []
        for i in ids:
            length = self.bm25.doc_len[i]
            title = len(terms & self.title_terms[i]) / size
            subtopic = self.corpus.subtopic[i].replace("_", " ")
            phrase_list = p["phrases"] or [p["text"]]
            rows.append([p["sparse"][i], p["sparse"][i] / top, p["dense"][i], p["rrf"][i],
                         p["rr"][0][i], p["rr"][1][i], title,
                         len(terms & self.abstract_terms[i]) / size, float(title > 0),
                         float(any(x.lower() in self.documents[i].lower() for x in phrase_list)),
                         len(terms & set(subtopic.split())) / 2,
                         len(terms), np.log(length), len(terms) / length])
        return pd.DataFrame(rows, columns=FEATURES, index=list(ids))

    def learned(self, query, ranker):
        p = self.phase1(query)
        top = p["order"][:CANDIDATES]
        X = self.features(p, top)
        s = predict(ranker, X)
        new = top[np.argsort(-s, kind="stable")]
        return np.concatenate([new, p["order"][CANDIDATES:]]), dict(zip(top, s)), X

def predict(ranker, X):
    return ranker.predict_proba(X)[:, 1] if hasattr(ranker, "predict_proba") else ranker.predict(X)
