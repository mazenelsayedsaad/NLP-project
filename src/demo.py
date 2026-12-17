"""Live demo: type a comment, get a probability from the TF-IDF component of the system.

Usage:  python src/demo.py      (run src/baselines.py once first)
"""
import joblib

from data import ROOT, clean

model = joblib.load(ROOT / "models" / "tfidf.joblib")
print("Type a YouTube comment (empty line to quit).")
while comment := input("> ").strip():
    p = model.predict_proba([clean(comment)])[0, 1]
    print(f"stereotype: {'yes' if p >= 0.5 else 'no'}  (p = {p:.2f})")
