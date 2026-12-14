"""Bonus: web demo of the selected system.

Usage (after run_all.sh):  python src/app.py
"""
import json

import gradio as gr
import joblib
import pandas as pd
import torch
from transformers import AutoTokenizer

from data import DESC, ROOT, TEXT, TITLE, clean
from train import CHECKPOINTS, ENCODER, SEEDS, VARIANTS, StereotypeModel, encode, predict

report = json.loads((ROOT / "results" / "report.json").read_text())
variant, kind = report["selected"].rsplit("_", 1)
tokenizer = AutoTokenizer.from_pretrained(ENCODER)
tfidf = joblib.load(ROOT / "models" / "tfidf.joblib")
models = []
for seed in SEEDS:
    model = StereotypeModel()
    model.load_state_dict(torch.load(CHECKPOINTS / f"{variant}_seed{seed}.pt",
                                     map_location="cpu", weights_only=True))
    models.append(model)


def classify(comment: str, title: str) -> dict:
    if not comment.strip():
        return {}
    df = pd.DataFrame([{TEXT: clean(comment), TITLE: clean(title), DESC: ""}])
    rows = encode(df, tokenizer, VARIANTS[variant]["context"])
    p = sum(float(predict(m, rows, [0], tokenizer.pad_token_id)[0]) for m in models) / len(models)
    if kind == "hybrid":
        w = report["tfidf_weight"]
        p = (1 - w) * p + w * float(tfidf.predict_proba(df[TEXT])[0, 1])
    return {"stereotype": p, "no stereotype": 1 - p}


gr.Interface(
    fn=classify,
    inputs=[gr.Textbox(label="Comment", lines=3), gr.Textbox(label="Video title (optional)")],
    outputs=gr.Label(label="Prediction"),
    title="Stereotype Detection Demo",
    description="Research demo. Predictions can be wrong; not for moderation decisions.",
    flagging_mode="never",
).launch(share=True)
