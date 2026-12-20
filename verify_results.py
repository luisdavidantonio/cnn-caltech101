"""Audit the split membership, validation choices, checkpoints and test denominators."""
import hashlib
import io
import json
import math
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

from run import (BUDGET, DEFAULT_DATA, FIELDS, RESULTS, SEEDS, SPLITS, SilhouetteCNN, arguments,
                 configuration, count_params, grid, image_groups, load_json, load_silhouettes,
                 notebook_data, one_pixel_groups, partition_key, partitions, select_settings, source_hash)

def check(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(None)
def parameter_count(nb, activation, bn, dropout, gap):
    return count_params(SilhouetteCNN(nb, activation, bn, dropout, gap))


def verify_history(row, history, n_train):
    name = f"{row.config_id}_s{row.seed}"
    check(set(history) == set(FIELDS), f"Missing history fields in {name}")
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
    patience = max(10, math.ceil(BUDGET["patience_steps"] / steps))
    stop = math.ceil(BUDGET["max_steps"] / steps)
    lowest, last = math.inf, 0
    for epoch, value in enumerate(loss, 1):
        if value < lowest - BUDGET["min_delta"]:
            lowest, last = value, epoch
        if epoch * steps >= BUDGET["min_steps"] and epoch - last >= patience:
            stop = min(stop, epoch)
            break
    check(row.epochs_run == stop and row.steps_run == stop * steps, f"Wrong stopping point in {name}")


def audit(df, settings, histories, indices):
    """Replay the search with saved scores instead of fitting models."""
    check(Counter(df.stage) == {"search_A": 180, "search_B": 45, "search_C": 60, "core": 60, "ext": 70},
          "Expected 285 tuning, 60 baseline and 70 extension fits")
    keys = {partition_key(s, i) for s in SPLITS for i in SEEDS}
    check(set(settings) == set(df.partition) == set(indices) == keys, "Incomplete partition coverage")
    check(len(histories) == len(df) and set(histories) ==
          {f"{r.config_id}_s{r.seed}" for r in df.itertuples()}, "History keys disagree")
    for (split, seed), block in df.groupby(["split", "seed"]):
        key = partition_key(split, seed)
        n_train, _, n_test = map(len, indices[key])
        rows = {r.config_id: r for r in block.itertuples()}
        check(len(rows) == len(block), f"Duplicate fit in {key}")

        def inspect_fit(stage, cfg, hp):
            expected = configuration(cfg, hp)
            cid = expected["config_id"]
            check(cid in rows, f"Missing {cid} in {key}")
            r = rows.pop(cid)
            for field, value in dict(expected, stage=stage, partition=key).items():
                check(getattr(r, field) == value, f"Wrong {field} in {cid}")
            params = parameter_count(r.nb, r.activation, r.use_bn, r.dropout_p, r.use_gap)
            check(r.num_params == params and r.train_time_sec > 0, f"Invalid parameters or time in {cid}")
            if stage.startswith("search"):
                check(pd.isna([r.test_acc, r.test_bal_acc, r.test_loss]).all(), f"Test scores during tuning in {key}")
            else:
                hits = r.test_acc * n_test
                check(0 <= r.test_acc <= 1 and 0 <= r.test_bal_acc <= 1 and 0 <= r.test_loss < math.inf,
                      f"Invalid test result in {cid}")
                check(abs(hits - round(hits)) < .001, f"Wrong test denominator in {cid}")
            verify_history(r, histories[f"{cid}_s{seed}"], n_train)
            return r._asdict()

        hp = select_settings(split, inspect_fit)
        check(hp == settings[key], f"Validation winners disagree in {key}")
        for stage in ("core", "ext"):
            for cfg in grid(split, stage):
                inspect_fit(stage, cfg, hp)
        check(not rows, f"Unexpected configuration in {key}")
    print(f"Verified {len(keys)} grouped partitions, {len(df)} fits, checkpoints and test denominators.")


def read_runs(source):
    options = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    return pd.read_csv(source, **options)


def reference_results(data, indices):
    ordered = np.array([np.concatenate(parts) for parts in indices.values()], dtype="<u2")
    check(hashlib.sha256(ordered.tobytes()).hexdigest() == data["split_hash"].item(), "Partition drift")
    df = read_runs(io.BytesIO(data["csv"].tobytes()))
    settings = json.loads(data["settings"].item())
    traces = np.split(data["history"], df.epochs_run.cumsum().to_numpy()[:-1], axis=1)
    histories = {f"{r.config_id}_s{r.seed}": dict(zip(FIELDS, trace.tolist()))
                 for r, trace in zip(df.itertuples(), traces)}
    return df, settings, histories


def verify(results=RESULTS, data=DEFAULT_DATA):
    X, Y, _ = load_silhouettes(data)
    groups = image_groups(X, Y)
    indices = partitions(X, Y, groups)
    if results == RESULTS and not results.exists():
        print("Checking the original measurements embedded in the notebook.")
        check(hashlib.sha256(X.tobytes() + Y.tobytes()).hexdigest() ==
              "e380b42a14f7e042b56784b256164bc1639b19e4bdefbfaeccc1ecdff672828a", "Dataset changed")
        records = reference_results(notebook_data(), indices)
        audit(*records, indices)
        return records
    saved = load_json(results / "partitions.json")
    check(saved is not None, f"No experiment in {results}")
    check(saved["script_sha256"] == source_hash(), "Unknown training code")
    check(saved["data_sha256"] == hashlib.sha256(X.tobytes() + Y.tobytes()).hexdigest(), "Dataset changed")
    check(saved["budget"] == BUDGET and saved["distinct_images"] == len(groups)
          and saved["duplicate_sizes"] == sorted(len(g) for g in groups if len(g) > 1), "Protocol changed")
    check(saved.get("one_pixel_groups") == [list(g) for g in one_pixel_groups(X)] and
          saved.get("flip_min_changed_pixels") == 9, "Near-duplicate safeguards changed")
    check(saved["partitions"] == indices, "Partition drift")
    df = read_runs(results / "runs.csv")
    check(set(df.device) == {saved["device"]}, "Mixed devices")
    settings, histories = (load_json(results / f"{name}.json") for name in ("best_hparams", "histories"))
    audit(df, settings, histories, saved["partitions"])
    return df, settings, histories


if __name__ == "__main__":
    args = arguments(__doc__)
    verify(args.results, args.data)
