"""Train the final learning-to-rank model used by the app.

Reads phase2/features.csv (written by the Part 2 notebook). The settings match
the notebook. Evaluation scores come from the notebook's leave-one-query-out
loop, never from this final model.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

import ltr

ROOT = Path(__file__).resolve().parent

data = pd.read_csv(ROOT / "phase2" / "features.csv")
model = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                  subsample=0.8, random_state=42)
model.fit(data[ltr.FEATURES], data["relevance"])
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "ltr_model.pkl")
print(f"Ranker trained on {len(data)} query-paper pairs")
