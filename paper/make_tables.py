"""Generate the LaTeX tables from results/ so the paper cannot drift from the code."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = pd.read_csv(ROOT / "results" / "summary.csv").set_index("system")
r = json.loads((ROOT / "results" / "report.json").read_text())
names = {"majority": "Majority class", "tfidf_comment": "TF-IDF + LR (comment)",
         "tfidf_comment_title": "TF-IDF + LR (+ title)", "minilm_frozen_lr": "Frozen MiniLM + LR",
         "comment": "A: comment only", "context": "B: A + video context",
         "multitask": "C: B + multi-task", "multitask_fgm": "D: C + FGM",
         "comment_ens": "A, seed ensemble", "context_ens": "B, seed ensemble",
         "multitask_ens": "C, seed ensemble", "comment_hybrid": "A + TF-IDF",
         "context_hybrid": "B + TF-IDF", "multitask_hybrid": "C + TF-IDF"}


def table(file, systems):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"System & $n$ & Dev F1 & Test F1 & Acc. \\", r"\midrule"]
    for k in systems:
        x = s.loc[k]
        cell = {}
        for part in ("dev", "test"):
            cell[part] = f"{x[part + '_macro_f1']:.3f}"
            if x.seeds > 1 and pd.notna(x[part + "_std"]):
                cell[part] += rf"$\pm${x[part + '_std']:.3f}"
        lines.append(rf"{names[k]} & {int(x.seeds)} & {cell['dev']} & {cell['test']} & "
                     rf"{x.test_accuracy:.3f} \\")
    (ROOT / "paper" / file).write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]))


table("tab_main.tex", ["majority", "tfidf_comment", "tfidf_comment_title", "minilm_frozen_lr",
                       "comment", "context", "multitask", "multitask_fgm"])
table("tab_ens.tex", ["comment_ens", "comment_hybrid", "context_ens", "context_hybrid",
                      "multitask_ens", "multitask_hybrid"])

lines = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"System (test) & P (yes) & R (yes) & F1 (yes) & Macro-F1 \\", r"\midrule"]
for k in [*list(names)[:8], r["selected"]]:
    x = s.loc[k]
    lines.append(rf"{names[k]} & {x.test_precision_yes:.3f} & {x.test_recall_yes:.3f} & "
                 rf"{x.test_f1_yes:.3f} & {x.test_macro_f1:.3f} \\")
(ROOT / "paper" / "tab_class.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]))

groups = [("Hate speech", "accuracy_by_hate_speech", ["no", "yes_implicit", "yes_explicit"]),
          ("Length (words)", "accuracy_by_length", ["1-10", "11-25", "26-50", "51+"]),
          ("Target", "accuracy_by_target",
           ["none", "individual_t", "group_t", "group_lgbtqia+"])]
lines = [r"\begin{tabular}{llcc}", r"\toprule", r"Factor & Value & $N$ & Acc. \\", r"\midrule"]
for title, key, values in groups:
    for v in values:
        n, acc = r[key][v]
        label = v.replace("_", r"\_")
        lines.append(rf"{title} & {label} & {n} & {acc:.3f} \\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
(ROOT / "paper" / "tab_err.tex").write_text("\n".join(lines + [r"\end{tabular}"]))
