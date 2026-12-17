"""Baselines: majority class, TF-IDF + logistic regression, frozen MiniLM + logistic regression.

Usage:  python src/baselines.py
"""
import joblib
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoModel, AutoTokenizer

from data import ROOT, TEXT, TITLE, labels, load, split

ENCODER = ROOT / "models" / "minilm"
RESULTS = ROOT / "results"


def tfidf_model():
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=4.0, max_iter=2000,
                                                      class_weight="balanced"))


@torch.no_grad()
def embed(texts: list[str]) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).eval()
    vectors = []
    for start in range(0, len(texts), 32):
        batch = tokenizer(texts[start:start + 32], padding=True, truncation=True,
                          max_length=128, return_tensors="pt")
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        vectors.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())
    return np.vstack(vectors)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load()
    y, parts = labels(df), split(df)
    train = parts["train"]
    comment = df[TEXT].to_numpy()
    with_title = (df[TEXT] + " [VIDEO] " + df[TITLE]).to_numpy()
    vectors = embed(df[TEXT].tolist())

    systems = {
        "majority": (DummyClassifier(strategy="most_frequent"), comment),
        "tfidf_comment": (tfidf_model(), comment),
        "tfidf_comment_title": (tfidf_model(), with_title),
        "minilm_frozen_lr": (LogisticRegression(C=4.0, max_iter=3000,
                                                class_weight="balanced"), vectors),
    }
    for name, (model, x) in systems.items():
        model.fit(x[train], y[train])
        probs = {p: model.predict_proba(x[parts[p]])[:, 1] for p in ("dev", "test")}
        np.savez(RESULTS / f"{name}_seed0.npz", **probs)
        if name == "tfidf_comment":
            (ROOT / "models").mkdir(exist_ok=True)
            joblib.dump(model, ROOT / "models" / "tfidf.joblib")
        print(f"done: {name}")


if __name__ == "__main__":
    main()
