"""Audit the saved experiment before generating figures or quoting its results."""
import argparse
import hashlib
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import run


def check(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=None)
def parameter_count(nb, activation, bn, dropout, gap):
    return run.count_params(run.SilhouetteCNN(nb, activation, bn, dropout, gap))


def verify_history(row, history, n_train):
    """Replay validation-based checkpoint selection and epoch-boundary stopping."""
    name = f"{row.config_id}_s{row.seed}"
    check(set(history) == {"train_loss", "val_loss", "train_acc", "val_acc"},
          f"Missing history fields in {name}")
    for field, values in history.items():
        check(len(values) == row.epochs_run and all(math.isfinite(x) and x >= 0 for x in values),
              f"Invalid {field} in {name}")
        if field.endswith("_acc"):
            check(max(values) <= 1, f"Invalid accuracy in {name}")
    acc, loss = history["val_acc"], history["val_loss"]
    best = max(range(len(acc)), key=lambda i: (acc[i], -loss[i]))
    check(row.best_epoch == best + 1 and math.isclose(acc[best], row.best_val_acc)
          and math.isclose(loss[best], row.best_val_loss), f"Wrong checkpoint in {name}")
    steps = math.ceil(n_train / row.batch_size)
    budget = run.BUDGET
    patience = max(10, math.ceil(budget["patience_steps"] / steps))
    minimum = math.ceil(budget["min_steps"] / steps)
    stop = math.ceil(budget["max_steps"] / steps)
    lowest, last = math.inf, 0
    for epoch, value in enumerate(loss, 1):
        if value < lowest - budget["min_delta"]:
            lowest, last = value, epoch
        if epoch >= minimum and epoch - last >= patience:
            stop = min(stop, epoch)
            break
    check(row.epochs_run == stop and row.steps_run == stop * steps, f"Wrong stopping point in {name}")


def verify_block(block, split, seed, selected, histories, sizes):
    """Reconstruct the search path and require exactly one copy of each planned fit."""
    key = run.partition_key(split, seed)
    check(not block.config_id.duplicated().any(), f"Duplicate fit in {key}")
    rows = {r.config_id: r for r in block.itertuples()}
    seen = set()

    def inspect(stage, cfg, hp):
        cid = cfg["config_id"] if "config_id" in cfg else run.config_id(**cfg)
        check(cid in rows, f"Missing {cid} in {key}")
        row = rows[cid]
        seen.add(cid)
        check((row.stage, row.split, row.seed, row.partition) == (stage, split, seed, key),
              f"Wrong stage or split for {cid} in {key}")
        for field in ("nb", "activation", "use_bn", "dropout_p", "use_gap", "augment"):
            check(getattr(row, field) == cfg.get(field, False), f"Wrong {field} in {cid}")
        expected_params = parameter_count(row.nb, row.activation, row.use_bn, row.dropout_p, row.use_gap)
        check(row.num_params == expected_params, f"Wrong parameter count in {cid}")
        is_search = stage.startswith("search_")
        source = cfg if is_search else hp
        lr = cfg["lr"] if is_search else hp["lr_by_act"][row.activation]
        check((row.lr, row.batch_size, row.weight_decay) ==
              (lr, source["batch_size"], source["weight_decay"]), f"Wrong settings for {cid} in {key}")
        metrics = [row.test_acc, row.test_bal_acc, row.test_loss]
        if is_search:
            check(all(pd.isna(v) for v in metrics), f"Test scores during tuning in {key}")
        else:
            check(0 <= row.test_acc <= 1 and 0 <= row.test_bal_acc <= 1 and
                  math.isfinite(row.test_loss) and row.test_loss >= 0, f"Invalid test result in {cid}")
            hits = row.test_acc * sizes[2]
            check(abs(hits - round(hits)) < 0.001, f"Wrong test denominator in {cid}")
        check(row.train_time_sec > 0, f"Invalid duration for {cid}")
        verify_history(row, histories[f"{cid}_s{seed}"], sizes[0])
        return row._asdict()

    actual = run.select_settings(split, inspect)
    check(actual == selected, f"Validation winners disagree in {key}")
    for stage in ("core", "ext"):
        for cfg in run.grid(split, stage):
            inspect(stage, cfg, actual)
    check(set(rows) == seen, f"Unexpected configurations in {key}")


def verify(results=run.RESULTS, data=run.DEFAULT_DATA):
    """Read the consolidated files only. No training or output changes."""
    manifest = run.load_json(results / "partitions.json")
    X, Y, _ = run.load_silhouettes(data)
    groups = run.image_groups(X, Y)
    check(hashlib.sha256(X.tobytes() + Y.tobytes()).hexdigest() == manifest["data_sha256"],
          "Dataset changed")
    check(hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest() == manifest["script_sha256"],
          "Results were made with a different run.py")
    check(manifest["budget"] == run.BUDGET and manifest["distinct_images"] == len(groups)
          and manifest["duplicate_sizes"] == sorted(len(g) for g in groups if len(g) > 1),
          "Unexpected training protocol or image groups")
    df = pd.read_csv(results / "runs.csv", float_precision="round_trip")
    check(Counter(df.stage) == {"search_A": 180, "search_B": 45, "search_C": 60, "core": 60, "ext": 70},
          "Expected 285 tuning, 60 baseline and 70 extension fits")
    check(set(df.device) == {manifest["device"]}, "Mixed devices")
    histories = run.load_json(results / "histories.json")
    settings = run.load_json(results / "best_hparams.json")
    keys = {run.partition_key(s, i) for s in run.SPLITS for i in run.SEEDS}
    check(set(settings) == set(df.partition) == set(manifest["partitions"]) == keys,
          "Incomplete partition coverage")
    check(len(histories) == len(df) and set(histories) ==
          {f"{r.config_id}_s{r.seed}" for r in df.itertuples()}, "History keys disagree")
    for split, ratios in run.SPLITS.items():
        for seed in run.SEEDS:
            key = run.partition_key(split, seed)
            indices = manifest["partitions"][key]
            run.validate_partition(indices, Y, groups)
            expected = run.split_indices(X, Y, ratios, seed, groups)
            check([p.tolist() for p in expected] == indices, f"Partition drift in {key}")
            verify_block(df[df.partition == key], split, seed, settings[key], histories, list(map(len, indices)))
    print(f"Verified {len(keys)} grouped partitions, {len(df)} fits, all checkpoints and test denominators.")
    return df, settings, histories


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=run.RESULTS)
    parser.add_argument("--data", type=Path, default=run.DEFAULT_DATA)
    args = parser.parse_args()
    verify(args.results, args.data)
