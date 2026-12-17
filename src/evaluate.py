"""Build every results table, the figure and the error analysis from results/*.npz.

Usage:  python src/evaluate.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from data import DESC, ID, ROOT, TEXT, TITLE, labels, load, scores, split

RESULTS = ROOT / "results"
SINGLE = ["majority", "tfidf_comment", "tfidf_comment_title", "minilm_frozen_lr",
          "comment", "context", "multitask", "multitask_fgm"]
BASELINES = SINGLE[:4]


def runs(name: str) -> list[dict]:
    files = sorted(RESULTS.glob(f"{name}_seed[0-9].npz"))
    return [dict(np.load(f)) for f in files]


def mean_probs(name: str, part: str) -> np.ndarray:
    return np.mean([r[part] for r in runs(name)], axis=0)


def bootstrap(y, groups, pred, reference=None, n=2000, seed=0) -> tuple[float, float]:
    """95% CI of macro-F1 (or of the difference to `reference`), resampling whole videos."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        value = f1_score(y[idx], pred[idx], average="macro")
        if reference is not None:
            value -= f1_score(y[idx], reference[idx], average="macro")
        values.append(value)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    df = load()
    y, parts = labels(df), split(df)
    groups = df.groupby([TITLE, DESC]).ngroup().to_numpy()
    probs, rows = {}, []

    def add(name, dev, test, seeds, spread=None):
        probs[name] = {"dev": dev, "test": test}
        row = {"system": name, "seeds": seeds}
        for part, p in (("dev", dev), ("test", test)):
            row |= {f"{part}_{k}": v for k, v in scores(y[parts[part]], p >= 0.5).items()}
        rows.append(row | (spread or {}))

    for name in SINGLE:
        all_runs = runs(name)
        if not all_runs:
            continue
        per_seed = {part: [scores(y[parts[part]], r[part] >= 0.5) for r in all_runs]
                    for part in ("dev", "test")}
        probs[name] = {p: mean_probs(name, p) for p in ("dev", "test")}
        row = {"system": name, "seeds": len(all_runs)}
        for part, values in per_seed.items():
            for key in values[0]:
                row[f"{part}_{key}"] = float(np.mean([v[key] for v in values]))
            row[f"{part}_std"] = float(np.std([v["macro_f1"] for v in values]))
        rows.append(row)

    # Seed ensembles and hybrid (transformer + TF-IDF) ensembles; weights tuned on dev only.
    weights = {}
    for name in ("comment", "context", "multitask"):
        add(f"{name}_ens", probs[name]["dev"], probs[name]["test"], len(runs(name)))
        grid = np.round(np.arange(0.0, 1.01, 0.1), 1)
        dev_f1 = [f1_score(y[parts["dev"]],
                           w * probs[name]["dev"] + (1 - w) * probs["tfidf_comment"]["dev"] >= 0.5,
                           average="macro") for w in grid]
        w = float(grid[int(np.argmax(dev_f1))])
        weights[f"{name}_hybrid"] = w
        add(f"{name}_hybrid",
            *[w * probs[name][p] + (1 - w) * probs["tfidf_comment"][p] for p in ("dev", "test")],
            len(runs(name)))

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "summary.csv", index=False, float_format="%.4f")

    # System selection uses the dev set only.
    candidates = [n for n in probs if n.endswith(("_ens", "_hybrid"))]
    selected = max(candidates, key=lambda n: f1_score(y[parts["dev"]], probs[n]["dev"] >= 0.5,
                                                       average="macro"))
    best_baseline = max(BASELINES, key=lambda n: f1_score(
        y[parts["dev"]], probs[n]["dev"] >= 0.5, average="macro"))
    test = parts["test"]
    pred, base = probs[selected]["test"] >= 0.5, probs[best_baseline]["test"] >= 0.5
    report = {
        "selected": selected, "tfidf_weight": 1 - weights.get(selected, 1.0),
        "best_baseline": best_baseline,
        "split_sizes": {k: int(len(v)) for k, v in parts.items()},
        "split_videos": {k: int(len(np.unique(groups[v]))) for k, v in parts.items()},
        "positive_rate": {k: float(y[v].mean()) for k, v in parts.items()},
        "selected_test_ci": bootstrap(y[test], groups[test], pred),
        "selected_minus_baseline_ci": bootstrap(y[test], groups[test], pred, base),
        "hybrid_weights": weights,
    }

    # Error analysis of the selected system on the internal test set.
    errors = df.iloc[test].assign(gold=y[test], pred=pred.astype(int),
                                  prob=probs[selected]["test"])
    errors["correct"] = errors.gold == errors.pred
    errors["length"] = pd.cut(errors[TEXT].str.split().str.len(), [0, 10, 25, 50, 10_000],
                              labels=["1-10", "11-25", "26-50", "51+"])
    report["confusion"] = pd.crosstab(errors.gold, errors.pred).values.tolist()
    for column in ("hate_speech", "length", "target"):
        grouped = errors.groupby(column, observed=True).correct.agg(["size", "mean"])
        report[f"accuracy_by_{column}"] = {
            str(k): [int(v["size"]), round(float(v["mean"]), 3)] for k, v in grouped.iterrows()}
    (RESULTS / "report.json").write_text(json.dumps(report, indent=2))
    # Contains dataset text: kept out of git.
    errors[~errors.correct].sort_values("prob")[
        [ID, TEXT, TITLE, "gold", "prob", "hate_speech", "target"]
    ].to_csv(RESULTS / "errors_test.tsv", sep="\t", index=False)

    shown = [r for r in rows if r["system"] in SINGLE or r["system"] == selected]
    x = np.arange(len(shown))
    plt.figure(figsize=(9, 4))
    for offset, part in ((-0.2, "dev"), (0.2, "test")):
        plt.bar(x + offset, [r[f"{part}_macro_f1"] for r in shown], 0.4,
                yerr=[r.get(f"{part}_std", 0) for r in shown], label=part, capsize=2)
    plt.xticks(x, [r["system"] for r in shown], rotation=30, ha="right")
    plt.ylabel("macro-F1")
    plt.ylim(0.3, 0.85)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "macro_f1.png", dpi=180)

    print(table[["system", "seeds", "dev_macro_f1", "test_macro_f1"]].to_string(index=False))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
