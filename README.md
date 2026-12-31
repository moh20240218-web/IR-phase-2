# arXiv cs.CV Search: Hybrid Retrieval and Learning-to-Rank

Search over 593 computer vision papers from arXiv.

Team: Aseel Jamal Asfour (20231149), Mohannad Adnan Alkashif (20240218)

**Demo video:** https://drive.google.com/file/d/1WXfIAryauYgam2EBf_tIKzJrj18DQlap/view?usp=sharing

## Corpus (Phase 1)
- Source: arXiv API, category cs.CV, submitted 2023-01-01 to 2026-10-31
- 593 papers: object detection 150, pose estimation 149, image segmentation 148, medical imaging 146
- Length: 28 short, 81 medium, 460 long, 24 with exactly 6 pages (unclassified)
- Exact search queries: `search_queries.json`

## Run (one command)
Requires Docker Desktop.

```
docker compose up --build
```

Then open http://localhost:8501. The first build downloads the libraries and the embedding model.

## Using the app
- Type a query. Quoted text is treated as a phrase.
- **Phase 1 fusion ranking:** BM25, Dense or Hybrid (Reciprocal Rank Fusion, k = 60).
- **Learned ranking:** gradient-boosted model re-ordering the top 20 Hybrid results. Each result shows its rank change and feature values.

## Results (20 queries, leave-one-query-out)
| System | P@10 | Recall@10 | MAP | nDCG@10 |
|---|---|---|---|---|
| Phase 1 fusion | 0.860 | 0.154 | 0.745 | 0.641 |
| Learned | 0.875 | 0.157 | 0.749 | 0.686 |

Only the nDCG@10 gain is significant (p = 0.019). Relevance labels were assigned by an AI assistant. See [the report](docs/evaluation_report.pdf).

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `ltr.py` | Phase 1 ranking, features and re-ranking |
| `train.py` | Trains the model used by the app |
| `phase2/` | Queries, labels, features and results |
| `phase2_part1_setup_and_labels.ipynb`, `phase2_new_queries.ipynb` | Queries and candidate pooling |
| `phase2_part2_model_and_evaluation.ipynb` | Model and evaluation |
| `models/` | BM25 index and embeddings |
| `ai-logs/` | AI usage transcripts and index |

## Known limitations
Spelling correction can damage technical terms (for example "CT" becomes "it"). The Phase 1 full-text file is not included, so snippets and phrase matching use titles and abstracts.
