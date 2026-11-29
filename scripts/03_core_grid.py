"""12 core configs x 5 paired seeds. Resumable: completed (config_id, seed) rows are skipped."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import SPLITS, load_silhouettes
from src.train import RUN_FIELDS, config_id, run_experiment
from src.utils import RESULTS, append_csv_row, get_device, load_json, read_csv_rows, save_json

SEEDS = [0, 1, 2, 3, 4]


def run_grid(configs, csv_path, hist_path, hp_override=None, fields=RUN_FIELDS):
    hp = load_json(RESULTS / "best_hparams.json")
    if hp is None:
        sys.exit("Run scripts/02_hparam_search.py first.")
    hp = hp | (hp_override or {})
    device = get_device()
    X, Y, _ = load_silhouettes()
    done = {(r["config_id"], int(r["seed"])) for r in read_csv_rows(csv_path)}
    histories = load_json(hist_path, {})
    total = len(configs) * len(SEEDS)
    for i, cfg in enumerate(configs):
        cid = config_id(**cfg)
        for seed in SEEDS:
            if (cid, seed) in done:
                continue
            row, hist = run_experiment(X, Y, seed=seed, hp=hp, device=device, **cfg)
            append_csv_row(row, csv_path, fields)
            histories[f"{cid}_s{seed}"] = hist
            save_json(histories, hist_path)
            print(f"[{i * len(SEEDS) + seed + 1}/{total}] {cid} seed={seed} "
                  f"test_acc={row['test_acc']:.4f} best_ep={row['best_epoch']}/"
                  f"{row['epochs_run']} {row['train_time_sec']:.0f}s", flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    configs = [dict(nb=nb, activation=act, split=split)
               for split in SPLITS for nb in (1, 3) for act in ("relu", "sigmoid")]
    run_grid(configs, RESULTS / "core_runs.csv", RESULTS / "core_histories.json")


if __name__ == "__main__":
    main()
