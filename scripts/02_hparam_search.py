"""Validation-only pre-search on 80/10/10 (seed 42). The test split is never evaluated here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.dataset import load_silhouettes
from src.train import run_experiment
from src.utils import RESULTS, get_device, save_json

SEED = 42
SPLIT = "80/10/10"
BASE = {"max_epochs": 100, "min_epochs": 30, "patience": 15, "min_delta": 1e-4}
LRS = [1e-4, 5e-4, 1e-3, 3e-3]
BATCH_SIZES = [32, 64, 128]
WEIGHT_DECAYS = [0.0, 1e-4, 5e-4, 1e-3]
FIELDS = ["stage", "nb", "activation", "lr", "batch_size", "weight_decay", "epochs_run",
          "best_epoch", "best_val_acc", "best_val_loss", "train_time_sec"]


def run(X, Y, device, stage, activation, lr, bs, wd, rows, histories):
    hp = BASE | {"lr": lr, "batch_size": bs, "weight_decay": wd}
    row, hist = run_experiment(X, Y, 3, activation, SPLIT, SEED, hp, device,
                               evaluate_test=False)
    row["stage"] = stage
    rows.append({k: row[k] for k in FIELDS})
    histories[f"{stage}_{activation}_lr{lr:g}_bs{bs}_wd{wd:g}"] = hist
    print(f"[{stage}] {activation} lr={lr:g} bs={bs} wd={wd:g} -> "
          f"val_acc={row['best_val_acc']:.4f} val_loss={row['best_val_loss']:.4f} "
          f"best_ep={row['best_epoch']}/{row['epochs_run']}", flush=True)
    return row


def best_of(rows):
    return max(rows, key=lambda r: (r["best_val_acc"], -r["best_val_loss"]))


def main():
    device = get_device()
    X, Y, _ = load_silhouettes()
    rows, histories = [], {}

    stage_a = [run(X, Y, device, "A", "relu", lr, bs, 0.0, rows, histories)
               for lr in LRS for bs in BATCH_SIZES]
    a = best_of(stage_a)
    stage_b = [a] + [run(X, Y, device, "B", "relu", a["lr"], a["batch_size"], wd, rows,
                         histories) for wd in WEIGHT_DECAYS if wd != 0.0]
    b = best_of(stage_b)

    sig = run(X, Y, device, "sigmoid_check", "sigmoid", b["lr"], b["batch_size"],
              b["weight_decay"], rows, histories)
    # If Sigmoid is still improving at the cap, extend the budget for every config.
    still_climbing = sig["epochs_run"] == BASE["max_epochs"] and sig["best_epoch"] > 0.9 * BASE["max_epochs"]
    max_epochs = 150 if still_climbing else BASE["max_epochs"]

    pd.DataFrame(rows).to_csv(RESULTS / "hparam_search.csv", index=False)
    save_json(histories, RESULTS / "hparam_histories.json")
    best = BASE | {"max_epochs": max_epochs, "lr": b["lr"], "batch_size": int(b["batch_size"]),
                   "weight_decay": b["weight_decay"], "optimizer": "Adam",
                   "betas": [0.9, 0.999], "search_split": SPLIT, "search_seed": SEED,
                   "selection": "max best_val_acc, ties -> min best_val_loss",
                   "sigmoid_check": {k: sig[k] for k in ("epochs_run", "best_epoch",
                                                         "best_val_acc", "best_val_loss")}}
    save_json(best, RESULTS / "best_hparams.json")
    print(best)


if __name__ == "__main__":
    main()
