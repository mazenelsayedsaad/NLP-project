"""Fine-tune MiniLM for stereotype detection (the four transformer variants).

Usage:
    python src/train.py                      # every variant and seed, resumable
    python src/train.py --variants context   # a subset
    python src/train.py --time-budget 270    # stop cleanly after ~270 s; rerun to continue
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from data import HATE_LABELS, ROOT, TEXT, context, labels, load, scores, split

ENCODER = str(ROOT / "models" / "minilm")
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "models" / "checkpoints"

# Each variant adds exactly one change to the previous one (ablation ladder).
VARIANTS = {
    "comment": {"context": False, "aux_weight": 0.0, "fgm_eps": 0.0},
    "context": {"context": True, "aux_weight": 0.0, "fgm_eps": 0.0},
    "multitask": {"context": True, "aux_weight": 0.5, "fgm_eps": 0.0},
    "multitask_fgm": {"context": True, "aux_weight": 0.5, "fgm_eps": 1.0},
}
SEEDS = [1, 2]
HP = {"epochs": 4, "batch_size": 16, "lr": 5e-5, "weight_decay": 0.01,
      "warmup": 0.1, "max_length": 128, "dropout": 0.2}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class StereotypeModel(nn.Module):
    """Shared encoder, [CLS] pooling, a stereotype head and an auxiliary hate-speech head."""

    def __init__(self, encoder: str = ENCODER):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder, add_pooling_layer=False)
        width = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(HP["dropout"])
        self.stereotype = nn.Linear(width, 2)
        self.hate = nn.Linear(width, len(HATE_LABELS))

    def forward(self, batch):
        pooled = self.dropout(self.encoder(**{k: v.to(self.hate.weight.device) for k, v in batch.items()}).last_hidden_state[:, 0])
        return self.stereotype(pooled), self.hate(pooled)


def encode(df, tokenizer, use_context: bool) -> list[dict]:
    second = context(df) if use_context else None
    # Only the context is truncated, unless the comment alone is already too long.
    rows = []
    for i, comment in enumerate(df[TEXT].tolist()):
        ids = tokenizer.encode(comment, add_special_tokens=False)[:HP["max_length"] - 3]
        first = [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
        tail = []
        room = HP["max_length"] - len(first) - 1
        if second and room > 0:
            tail = tokenizer.encode(second[i], add_special_tokens=False)[:room]
            tail = [*tail, tokenizer.sep_token_id]
        rows.append({"input_ids": first + tail,
                     "token_type_ids": [0] * len(first) + [1] * len(tail)})
    return rows


def collate(rows: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    width = max(len(r["input_ids"]) for r in rows)

    def pad(key, value):
        return torch.tensor([r[key] + [value] * (width - len(r[key])) for r in rows])

    batch = {"input_ids": pad("input_ids", pad_id), "token_type_ids": pad("token_type_ids", 0)}
    batch["attention_mask"] = torch.tensor(
        [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows])
    return batch


def make_batches(indices, rows, seed: int) -> list[list[int]]:
    """Shuffle, then sort by length inside large pools so padding stays small."""
    rng = random.Random(seed)
    order = list(indices)
    rng.shuffle(order)
    size, pool = HP["batch_size"], HP["batch_size"] * 20
    batches = []
    for start in range(0, len(order), pool):
        chunk = sorted(order[start:start + pool], key=lambda i: len(rows[i]["input_ids"]))
        batches += [chunk[j:j + size] for j in range(0, len(chunk), size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def predict(model, rows, indices, pad_id: int) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(indices), 32):
        batch = collate([rows[i] for i in indices[start:start + 32]], pad_id)
        probs.append(torch.softmax(model(batch)[0], -1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def run(variant: str, seed: int, deadline: float, save_model: bool = False) -> bool:
    """Train one (variant, seed). Returns False if interrupted by the time budget."""
    name = f"{variant}_seed{seed}"
    if (RESULTS / f"{name}.npz").exists() and (
            not save_model or (CHECKPOINTS / f"{name}.pt").exists()):
        return True
    cfg = VARIANTS[variant]
    set_seed(seed)
    df = load()
    parts = split(df)
    y = torch.tensor(labels(df))
    hate = torch.tensor(df["hate_speech"].map(HATE_LABELS).to_numpy())
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    pad_id = tokenizer.pad_token_id
    rows = encode(df, tokenizer, cfg["context"])

    model = StereotypeModel().to("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=HP["lr"],
                                  weight_decay=HP["weight_decay"])
    per_epoch = math.ceil(len(parts["train"]) / HP["batch_size"])
    total = per_epoch * HP["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * HP["warmup"]), total)
    loss_fn = nn.CrossEntropyLoss()

    state_file = CHECKPOINTS / f"{name}.state.pt"
    step, history = 0, []
    if state_file.exists():
        state = torch.load(state_file, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        step, history = state["step"], state["history"]

    while step < total:
        epoch, position = divmod(step, per_epoch)
        batches = make_batches(parts["train"], rows, seed * 100 + epoch)
        for indices in batches[position:]:
            if time.time() > deadline:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                            "step": step, "history": history}, state_file)
                return False
            model.train()
            batch = collate([rows[i] for i in indices], pad_id)

            def loss():
                stereo_logits, hate_logits = model(batch)
                value = loss_fn(stereo_logits, y[indices].to(stereo_logits.device))
                if cfg["aux_weight"]:
                    value = value + cfg["aux_weight"] * loss_fn(hate_logits, hate[indices].to(hate_logits.device))
                return value

            loss().backward()
            if cfg["fgm_eps"]:  # Fast Gradient Method (Miyato et al., 2017)
                weight = model.encoder.embeddings.word_embeddings.weight
                norm = weight.grad.norm()
                if norm > 0:
                    delta = cfg["fgm_eps"] * weight.grad / norm
                    weight.data.add_(delta)
                    loss().backward()
                    weight.data.sub_(delta)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
        dev = scores(y[parts["dev"]], predict(model, rows, parts["dev"], pad_id) >= 0.5)
        history.append(dev["macro_f1"])
        print(f"{name} epoch {len(history)}/{HP['epochs']} dev macro-F1 {dev['macro_f1']:.4f}",
              flush=True)

    np.savez(RESULTS / f"{name}.npz",
             dev=predict(model, rows, parts["dev"], pad_id),
             test=predict(model, rows, parts["test"], pad_id))
    (RESULTS / f"{name}.history.json").write_text(json.dumps(history))
    if save_model:
        torch.save(model.state_dict(), CHECKPOINTS / f"{name}.pt")
    state_file.unlink(missing_ok=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--time-budget", type=float, default=float("inf"))
    parser.add_argument("--save-models", action="store_true",
                        help="keep the final weights (~90 MB per run) for predict.py")
    args = parser.parse_args()
    deadline = time.time() + args.time_budget
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            if time.time() > deadline or not run(variant, seed, deadline, args.save_models):
                print("Time budget reached; rerun the same command to continue.")
                return
    print("All requested runs are complete.")


if __name__ == "__main__":
    main()
