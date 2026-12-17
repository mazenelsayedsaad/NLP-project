"""Write a submission file for an unlabelled file using the system selected on dev.

Usage:
    python src/predict.py path/to/test.tsv --out submission.tsv
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoTokenizer

from data import ID, ROOT, TEXT, load
from train import CHECKPOINTS, ENCODER, SEEDS, VARIANTS, StereotypeModel, encode, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "submission.tsv")
    args = parser.parse_args()

    report = json.loads((ROOT / "results" / "report.json").read_text())
    variant, kind = report["selected"].rsplit("_", 1)
    df = load(args.input)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    rows = encode(df, tokenizer, VARIANTS[variant]["context"])

    runs = []
    for seed in SEEDS:
        path = CHECKPOINTS / f"{variant}_seed{seed}.pt"
        if not path.exists():
            raise SystemExit(f"Missing {path.name}. Run: python src/train.py "
                             f"--variants {variant} --save-models")
        model = StereotypeModel()
        model.load_state_dict(torch.load(path, weights_only=True))
        runs.append(predict(model, rows, list(range(len(df))), tokenizer.pad_token_id))
    probs = np.mean(runs, axis=0)

    if kind == "hybrid":
        weight = report["tfidf_weight"]
        tfidf = joblib.load(ROOT / "models" / "tfidf.joblib")
        probs = (1 - weight) * probs + weight * tfidf.predict_proba(df[TEXT])[:, 1]

    df.assign(stereotype=np.where(probs >= 0.5, "yes", "no"))[[ID, "stereotype"]].to_csv(
        args.out, sep="\t", index=False)
    print(f"Wrote {len(df)} predictions to {args.out}")


if __name__ == "__main__":
    main()
