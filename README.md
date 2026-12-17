# StereoQueerEval (SemEval-2027 Task 8), Subtask A, English

Binary stereotype detection in YouTube comments: baselines, a fine-tuned MiniLM
(with video context, multi-task and FGM variants) and a hybrid with TF-IDF.

## Results (internal video-grouped splits, macro-F1)

| System | Seeds | Dev | Test |
|---|---|---|---|
| Majority | 1 | 0.358 | 0.358 |
| TF-IDF + LR | 1 | 0.718 | 0.725 |
| Frozen MiniLM + LR | 1 | 0.702 | 0.715 |
| A: comment only | 2 | 0.765 | 0.757 |
| B: + video context | 2 | 0.739 | 0.726 |
| C: + multi-task | 2 | 0.750 | 0.740 |
| D: + FGM | 1 | 0.732 | 0.749 |
| **B + TF-IDF (selected on dev)** | 2 | **0.773** | **0.749** |

The gain over TF-IDF is not statistically reliable (95% CI -0.017 to 0.066).
There is no official leaderboard result yet.

## Requirements
- Python 3.13 (final run on Google Colab; also ran on Python 3.12), about 3 GB RAM, about 2 GB free disk, no GPU needed
- Internet access to `registry.npmjs.org` (encoder download) and PyPI
- Node.js with `pptxgenjs` (only to rebuild the slides); LaTeX (only to rebuild the paper)

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# copy StereoQueerEval_EN_training.tsv into data/
bash run_all.sh
```
`run_all.sh` takes roughly 1.5-2.5 hours on one CPU core. Outputs:

| File | Content |
|---|---|
| `results/summary.csv` | all metrics (the table above) |
| `results/report.json` | selected system, confidence intervals, error breakdown |
| `results/macro_f1.png` | figure |
| `results/errors_test.tsv` | misclassified test comments (not committed) |

If training is interrupted, or must run in short sessions, use
`python src/train.py --time-budget 270` and repeat; it resumes from a checkpoint.
Finished runs are detected by `results/<variant>_seed<n>.npz`; delete these to retrain.

Seeds: split 13, training 1 and 2 (D: seed 1). Expect differences of about 0.01
across hardware or library versions. The numbers above come from the final run on Google Colab (the first run on one CPU core gave
slightly different scores, e.g. 0.739 test for the selected system). The steps were run individually; `run_all.sh` has not been run end to end in a clean environment.

## Predict on the official test set and submit
```bash
python src/predict.py path/to/test.tsv --out submission.tsv
python src/demo.py      # interactive demo (TF-IDF component)
```
The input needs the training file's `StereoQueerEval_id`, `yt_title`, `yt_description`
and `yt_comment` columns. **Check the submission format and official metric against the
task guidelines before uploading**; they were not verified (we assume macro-F1).

## Layout
```
src/       encoder.py data.py baselines.py train.py evaluate.py predict.py demo.py
results/   metrics, per-run probabilities, figure
paper/     main.tex, refs.bib, make_tables.py, main.pdf (ACL style)
slides/    make_slides.js, presentation.pptx
data/      put the TSV here (never commit it: task data usage agreement)
```

## External resources
- `all-MiniLM-L6-v2` (Apache-2.0; Wang et al. 2020, Reimers and Gurevych 2019), from the pinned npm
  package `@maycombhq/embed-model@2.0.0-beta.33`, SHA-256 verified
- PyTorch, Hugging Face Transformers, scikit-learn
- ACL style files from `acl-org/acl-style-files`

## Use of AI assistants
Claude (Anthropic) wrote the initial code, ran the initial experiments and drafted the paper and
slides at the team's request. The team reviewed the work, reran the experiments on Google Colab
and takes full responsibility for the submission.

## Individual contributions
| Member | Experiments and modelling owned |
|---|---|
| Mazen ELasyed saad | TF-IDF baselines and the hybrid |
| Wael Mounir Hussein | MiniLM fine-tuning |
| yousry Hani Mohamed | Multi-task learning and FGM |
