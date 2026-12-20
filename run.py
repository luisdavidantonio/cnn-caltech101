"""CalTech 101 Silhouettes CNN experiments: benchmark, search, core grid, and extensions."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "caltech101_silhouettes_28.mat"
RESULTS = ROOT / "results" / "grouped"
BUDGET = dict(min_steps=1200, patience_steps=800, max_steps=6000, min_delta=1e-4)
SPLITS = {"80/10/10": (0.8, 0.1, 0.1), "40/20/40": (0.4, 0.2, 0.4), "10/10/80": (0.1, 0.1, 0.8)}
SEEDS = [0, 1, 2, 3, 4]
CHANNELS = {1: [128], 3: [32, 64, 128]}
RUN_FIELDS = [
    "stage", "partition", "config_id", "nb", "activation", "split", "use_bn", "dropout_p", "use_gap",
    "augment", "seed", "num_params", "lr", "batch_size", "weight_decay", "steps_run",
    "epochs_run", "best_epoch", "best_val_acc", "best_val_loss", "test_acc", "test_bal_acc",
    "test_loss", "train_time_sec", "device",
]


def get_device(prefer=None):
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def load_silhouettes(path=DEFAULT_DATA):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    d = scipy.io.loadmat(path)
    # Rows store 28x28 images column-major (MATLAB convention); transpose to upright orientation.
    X = np.ascontiguousarray(d["X"].reshape(-1, 28, 28).transpose(0, 2, 1), dtype=np.float32)[:, None]
    Y = d["Y"].ravel().astype(np.int64) - 1
    classnames = [str(c[0]) for c in d["classnames"].ravel()]
    assert X.shape == (8671, 1, 28, 28) and Y.shape == (8671,)
    assert Y.min() == 0 and Y.max() == 100 and len(np.unique(Y)) == 101
    return X, Y, classnames


def image_groups(X, Y):
    """Treat every copy of a binary silhouette as a single sampling unit."""
    if not np.all((X == 0) | (X == 1)):
        raise ValueError("Expected binary images")
    keys = np.packbits(X.reshape(len(X), -1).astype(np.uint8), axis=1)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key.tobytes()].append(i)
    for g in groups.values():
        if len(g) > 1 and len(set(Y[g])) != 1:
            raise ValueError("Identical images have conflicting labels")
    return list(groups.values())


def split_indices(X, Y, ratios, seed, groups=None):
    """Keep the original stratified sample sizes while assigning duplicates together.

    First compute class quotas, then place repeated images and fill with singletons.
    A group can exceed a class quota (25 copies in a class of 52). Restore exact
    split sizes with the singleton moves that least increase squared class error.
    """
    train_r, val_r, test_r = ratios
    if not math.isclose(sum(ratios), 1.0):
        raise ValueError("Invalid split ratios")
    tv, te = train_test_split(np.arange(len(Y)), test_size=test_r, stratify=Y, random_state=seed)
    tr, va = train_test_split(tv, test_size=val_r / (train_r + val_r),
                              stratify=Y[tv], random_state=seed + 1000)
    target = np.stack([np.bincount(Y[i], minlength=int(Y.max()) + 1) for i in (tr, va, te)], axis=1)
    if target.min() < 1:
        raise ValueError("Each class needs at least one row per subset")
    groups = image_groups(X, Y) if groups is None else groups
    rng = np.random.default_rng(seed)
    singles = defaultdict(list)
    repeated = []
    for g in groups:
        if len(g) == 1:
            singles[Y[g[0]]].append(g[0])
        else:
            repeated.append(g)

    parts = [[], [], []]
    fixed = np.zeros_like(target)
    for g in sorted(repeated, key=len, reverse=True):
        c = Y[g[0]]
        room = target[c] - fixed[c]
        fits = np.flatnonzero(room >= len(g))
        if len(fits):
            j = rng.choice(fits, p=room[fits] / room[fits].sum())
        else:
            j = rng.choice(np.flatnonzero(room == room.max()))
        parts[j].extend(g)
        fixed[c, j] += len(g)

    counts = np.maximum(fixed, target)
    floor = np.maximum(fixed, 1)
    for c in range(len(counts)):
        while counts[c].sum() > target[c].sum():
            eligible = np.flatnonzero(counts[c] > floor[c])
            if not len(eligible):
                raise ValueError("Impossible to represent every class with intact groups")
            diff = (counts - target)[c, eligible]
            counts[c, rng.choice(eligible[diff == diff.max()])] -= 1
    delta = (counts - target).sum(axis=0)
    while delta.any():
        src, dst = delta.argmax(), delta.argmin()
        eligible = np.flatnonzero(counts[:, src] > floor[:, src])
        if not len(eligible):
            raise ValueError("Cannot balance subsets without splitting a group")
        err = (counts - target)[eligible]
        cost = err[:, dst] - err[:, src]
        c = rng.choice(eligible[cost == cost.min()])
        counts[c, src] -= 1
        counts[c, dst] += 1
        delta[src] -= 1
        delta[dst] += 1

    for c, sizes in enumerate(counts - fixed):
        pool = rng.permutation(singles[c]).astype(int)
        for part, ids in zip(parts, np.split(pool, sizes.cumsum()[:-1])):
            part.extend(ids.tolist())
    ids = tuple(rng.permutation(p) for p in parts)
    validate_partition(ids, Y, groups)
    return ids


def validate_partition(ids, Y, groups):
    flat = np.concatenate(ids)
    if not np.array_equal(np.sort(flat), np.arange(len(Y))):
        raise ValueError("Overlapping or missing rows")
    subset = np.empty(len(Y), dtype=int)
    for j, part in enumerate(ids):
        if len(np.unique(Y[part])) != len(np.unique(Y)):
            raise ValueError("Missing classes")
        subset[part] = j
    if any(len(g) > 1 and np.any(subset[g] != subset[g[0]]) for g in groups):
        raise ValueError("Duplicate images crossed subsets")


def make_splits(X, Y, ratios, seed):
    return tuple((X[i], Y[i]) for i in split_indices(X, Y, ratios, seed))


def iter_batches(x, y, batch_size, shuffle=False, generator=None):
    n = len(y)
    if shuffle:
        idx = torch.randperm(n, generator=generator).to(x.device)
        for b in idx.split(batch_size):
            yield x[b], y[b]
    else:
        for i in range(0, n, batch_size):
            yield x[i:i + batch_size], y[i:i + batch_size]


class SilhouetteCNN(nn.Module):
    def __init__(self, nb, activation, use_bn=False, dropout_p=0.0, use_gap=False, num_classes=101):
        super().__init__()
        if activation not in ("relu", "sigmoid"):
            raise ValueError(f"Unsupported activation: {activation}")
        if nb not in CHANNELS:
            raise ValueError(f"Unsupported nb: {nb}")
        layers, in_ch, size = [], 1, 28
        for out_ch in CHANNELS[nb]:
            layers.append(nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True) if activation == "relu" else nn.Sigmoid())
            layers.append(nn.MaxPool2d(2, 2))
            in_ch, size = out_ch, size // 2
        self.features = nn.Sequential(*layers)
        self.flat_dim = in_ch if use_gap else in_ch * size * size
        head = ([nn.AdaptiveAvgPool2d(1), nn.Flatten()] if use_gap else [nn.Flatten()])
        if dropout_p > 0.0:
            head.append(nn.Dropout(dropout_p))
        head.append(nn.Linear(self.flat_dim, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


@torch.no_grad()
def evaluate(model, x, y, criterion, batch_size=1024):
    model.eval()
    loss_sum, preds, n = 0.0, [], len(y)
    for xb, yb in iter_batches(x, y, batch_size, shuffle=False):
        logits = model(xb)
        loss_sum += criterion(logits, yb).item() * len(yb)
        preds.append(logits.argmax(1))
    pred = torch.cat(preds)
    acc = (pred == y).float().mean().item()
    bal_acc = float(balanced_accuracy_score(y.cpu().numpy(), pred.cpu().numpy()))
    return loss_sum / n, acc, bal_acc


def train_one_epoch(model, x, y, batch_size, criterion, optimizer, generator, augment=False):
    model.train()
    dev = x.device
    loss_sum = torch.zeros((), device=dev)
    correct = torch.zeros_like(loss_sum)
    n, steps = len(y), 0
    for xb, yb in iter_batches(x, y, batch_size, shuffle=True, generator=generator):
        if augment:
            flip = torch.rand(len(xb), 1, 1, 1, device=dev) < 0.5
            xb = torch.where(flip, xb.flip(-1), xb)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(yb)
        correct += (logits.detach().argmax(1) == yb).sum()
        steps += 1
    return loss_sum.item() / n, correct.item() / n, steps


def fit(model, tr, va, lr, weight_decay, batch_size, seed, min_steps=1200, patience_steps=800,
        max_steps=6000, min_delta=1e-4, augment=False):
    """Check validation at epoch boundaries. The minimum budget gates stopping only."""
    dev = next(model.parameters()).device
    x_tr, y_tr = torch.from_numpy(tr[0]).to(dev), torch.from_numpy(tr[1]).to(dev)
    x_va, y_va = torch.from_numpy(va[0]).to(dev), torch.from_numpy(va[1]).to(dev)
    steps_per_ep = math.ceil(len(y_tr) / batch_size)
    max_epochs = math.ceil(max_steps / steps_per_ep)
    min_epochs = math.ceil(min_steps / steps_per_ep)
    patience = max(10, math.ceil(patience_steps / steps_per_ep))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999),
                                 weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best = {"acc": -1.0, "loss": float("inf"), "epoch": 0, "state": None}
    best_es_loss, bad_epochs, steps_run = float("inf"), 0, 0

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc, ep_steps = train_one_epoch(
            model, x_tr, y_tr, batch_size, criterion, optimizer, g, augment=augment
        )
        steps_run += ep_steps
        va_loss, va_acc, _ = evaluate(model, x_va, y_va, criterion)
        for k, v in zip(hist, (tr_loss, tr_acc, va_loss, va_acc)):
            hist[k].append(v)

        if va_acc > best["acc"] or (va_acc == best["acc"] and va_loss < best["loss"]):
            best.update(acc=va_acc, loss=va_loss, epoch=epoch, state=copy.deepcopy(model.state_dict()))

        if va_loss < best_es_loss - min_delta:
            best_es_loss, bad_epochs = va_loss, 0
        else:
            bad_epochs += 1
        if epoch >= min_epochs and bad_epochs >= patience:
            break

    model.load_state_dict(best["state"])
    return model, hist, {
        "steps_run": steps_run, "epochs_run": epoch, "best_epoch": best["epoch"],
        "best_val_acc": best["acc"], "best_val_loss": best["loss"],
    }


def config_id(nb, activation, split, use_bn=False, dropout_p=0.0, use_gap=False, augment=False):
    cid = f"nb{nb}_{activation}_{split.replace('/', '-')}"
    if use_bn:
        cid += "_bn"
    if dropout_p > 0:
        cid += f"_do{dropout_p:g}"
    if use_gap:
        cid += "_gap"
    if augment:
        cid += "_hflip"
    return cid


def run_experiment(parts, stage, cfg, seed, hp, device):
    # A search receives only two subsets. Test data enters after checkpoint selection.
    tr, va = parts[:2]
    seed_everything(seed)
    lr = cfg["lr"] if "lr" in cfg else hp["lr_by_act"][cfg["activation"]]
    bs = cfg["batch_size"] if "batch_size" in cfg else hp["batch_size"]
    wd = cfg["weight_decay"] if "weight_decay" in cfg else hp["weight_decay"]
    model = SilhouetteCNN(
        cfg["nb"], cfg["activation"], use_bn=cfg.get("use_bn", False),
        dropout_p=cfg.get("dropout_p", 0.0), use_gap=cfg.get("use_gap", False),
    ).to(device)

    t0 = time.perf_counter()
    model, hist, info = fit(
        model, tr, va, lr=lr, weight_decay=wd, batch_size=bs, seed=seed,
        min_steps=hp["min_steps"], patience_steps=hp["patience_steps"],
        max_steps=hp["max_steps"], min_delta=hp["min_delta"],
        augment=cfg.get("augment", False),
    )
    synchronize(device)
    train_time = time.perf_counter() - t0

    test_loss = test_acc = test_bal_acc = None
    if stage in ("core", "ext"):
        te = parts[2]
        x_te = torch.from_numpy(te[0]).to(device)
        y_te = torch.from_numpy(te[1]).to(device)
        test_loss, test_acc, test_bal_acc = evaluate(model, x_te, y_te, nn.CrossEntropyLoss())

    cid = cfg.get("config_id") or config_id(
        cfg["nb"], cfg["activation"], cfg["split"],
        use_bn=cfg.get("use_bn", False), dropout_p=cfg.get("dropout_p", 0.0),
        use_gap=cfg.get("use_gap", False), augment=cfg.get("augment", False),
    )
    row = {
        "stage": stage, "partition": partition_key(cfg["split"], seed), "config_id": cid, "nb": cfg["nb"], "activation": cfg["activation"],
        "split": cfg["split"], "use_bn": cfg.get("use_bn", False),
        "dropout_p": cfg.get("dropout_p", 0.0), "use_gap": cfg.get("use_gap", False),
        "augment": cfg.get("augment", False), "seed": seed, "num_params": count_params(model),
        "lr": lr, "batch_size": bs, "weight_decay": wd, **info,
        "test_acc": test_acc, "test_bal_acc": test_bal_acc, "test_loss": test_loss,
        "train_time_sec": round(train_time, 2), "device": str(device),
    }
    return row, hist


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_epoch(model, tr, va, device, epochs=10, batch=64):
    """Time complete epochs, including validation, using the actual epoch count."""
    budget = epochs * math.ceil(len(tr[1]) / batch)
    synchronize(device)
    start = time.perf_counter()
    _, _, info = fit(model, tr, va, lr=1e-3, weight_decay=0.0, batch_size=batch, seed=0,
                     min_steps=budget, max_steps=budget, patience_steps=budget)
    synchronize(device)
    return round((time.perf_counter() - start) / info["epochs_run"], 4), info["epochs_run"]


def stage_bench(X, Y, names, device, results):
    counts = np.bincount(Y, minlength=101)
    order = np.argsort(counts)[::-1]
    save_json({
        "n_images": int(len(Y)), "image_shape": list(X.shape[1:]), "n_classes": 101,
        "pixel_values": sorted(float(v) for v in np.unique(X)),
        "encoding": "object=0, background=1", "mean_object_fraction": float(1 - X.mean()),
        "class_count_min": int(counts.min()), "class_count_median": float(np.median(counts)),
        "class_count_max": int(counts.max()),
        "largest_classes": {names[i]: int(counts[i]) for i in order[:5]},
        "smallest_classes": {names[i]: int(counts[i]) for i in order[-5:]},
        "split_sizes": {s: [len(p[1]) for p in make_splits(X, Y, r, 0)] for s, r in SPLITS.items()},
        "min_class_count_per_split_seed0": {
            s: [int(np.bincount(p[1], minlength=101).min()) for p in make_splits(X, Y, r, 0)]
            for s, r in SPLITS.items()
        },
    }, results / "eda_summary.json")

    tr, va, _ = make_splits(X, Y, SPLITS["80/10/10"], seed=0)
    devices = [device] + ([torch.device("cpu")] if device.type != "cpu" else [])
    bench = {}
    for d in devices:
        bench[d.type] = {}
        for nb in (1, 3):
            seed_everything(0)
            m = SilhouetteCNN(nb, "relu").to(d)
            seconds, epochs = benchmark_epoch(m, tr, va, d)
            bench[d.type][f"nb{nb}_sec_per_epoch"] = seconds
            bench[d.type][f"nb{nb}_epochs"] = epochs

    info = {
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(),
        "selected_device": device.type, "benchmark_epochs": epochs, "benchmark_batch_size": 64,
        "benchmark": bench,
    }
    save_json(info, results / "env_info.json")
    print(json.dumps(info, indent=2), flush=True)


EXT_VARIANTS = [
    dict(nb=3, activation="sigmoid", use_bn=True),
    dict(nb=3, activation="relu", use_bn=True),
    dict(nb=3, activation="relu", dropout_p=0.5),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.5),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.5, augment=True),
    dict(nb=1, activation="relu", dropout_p=0.5),
    dict(nb=1, activation="relu", use_gap=True),
]


def partition_key(split, seed):
    return f"{split.replace('/', '-')}_s{seed}"


def prepare_partitions(X, Y, device, results):
    """Freeze the data and code identity before the first fit. Never mix protocols."""
    groups = image_groups(X, Y)
    partitions = {partition_key(s, seed): [i.tolist() for i in split_indices(X, Y, r, seed, groups)]
                  for s, r in SPLITS.items() for seed in SEEDS}
    manifest = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": hashlib.sha256(X.tobytes() + Y.tobytes()).hexdigest(),
        "device": str(device), "torch": str(torch.__version__), "budget": BUDGET,
        "distinct_images": len(groups), "duplicate_sizes": sorted(len(g) for g in groups if len(g) > 1),
        "partition_order": ["train", "validation", "test"], "partitions": partitions,
    }
    path = results / "partitions.json"
    if path.exists():
        if load_json(path) != manifest:
            raise ValueError("Incompatible experiment. Use --results with a new directory.")
    elif results.exists() and any(results.iterdir()):
        raise ValueError("Unrecognised results directory. Choose an empty --results directory.")
    else:
        save_json(manifest, path)
    return partitions


def select_settings(split, run):
    """Three stages on one partition. Carry forward the zero-decay winner for free."""
    def trial(stage, activation, lr, bs, wd):
        cfg = dict(nb=3, activation=activation, split=split, lr=lr, batch_size=bs, weight_decay=wd)
        cfg["config_id"] = f"{stage}_{config_id(3, activation, split)}_lr{lr:g}_bs{bs}_wd{wd:g}"
        return run(stage, cfg, BUDGET)

    def best(rows):
        return max(rows, key=lambda r: (r["best_val_acc"], -r["best_val_loss"]))

    a = best([trial("search_A", "relu", lr, bs, 0.0)
              for lr in (1e-4, 5e-4, 1e-3, 3e-3) for bs in (32, 64, 128)])
    b = best([a] + [trial("search_B", "relu", a["lr"], a["batch_size"], wd)
                    for wd in (1e-4, 5e-4, 1e-3)])
    c = best([trial("search_C", "sigmoid", lr, b["batch_size"], b["weight_decay"])
              for lr in (5e-4, 1e-3, 3e-3, 1e-2)])
    return BUDGET | {"batch_size": b["batch_size"], "weight_decay": b["weight_decay"],
                     "lr_by_act": {"relu": b["lr"], "sigmoid": c["lr"]},
                     "optimizer": "Adam", "betas": [0.9, 0.999]}


def grid(split, stage):
    if stage == "core":
        return [dict(nb=nb, activation=act, split=split) for nb in (1, 3) for act in ("relu", "sigmoid")]
    if stage == "ext" and split != "40/20/40":
        return [v | {"split": split} for v in EXT_VARIANTS]
    return []


def run_partition(X, Y, split, seed, indices, device, stages, results):
    """Resume one paired comparison from its atomic journal, even during tuning."""
    key = partition_key(split, seed)
    journal = results / "journals" / f"{key}.json"
    records = load_json(journal, {})
    parts = [(X[i], Y[i]) for i in indices[:2]]

    def run(stage, cfg, hp):
        cid = cfg["config_id"] if "config_id" in cfg else config_id(**cfg)
        if cid in records:
            rec = records[cid]
            if rec["hp"] != hp or rec["row"]["partition"] != key or rec["row"]["stage"] != stage:
                raise ValueError(f"Incompatible cached run {key} {cid}")
            return rec["row"]
        if stage.startswith("search_") and "search" not in stages:
            raise ValueError(f"Run --stage search first for {key}")
        row, hist = run_experiment(parts, stage, cfg, seed, hp, device)
        records[cid] = {"row": row, "history": hist, "hp": hp}
        save_json(records, journal)
        print(f"{key} {len(records):2d} {cid} val={row['best_val_acc']:.4f} "
              f"test={row['test_acc']} {row['train_time_sec']:.2f}s", flush=True)
        return row

    hp = select_settings(split, run)
    if "core" in stages or "ext" in stages:
        parts.append((X[indices[2]], Y[indices[2]]))
        for stage in ("core", "ext"):
            if stage in stages:
                for cfg in grid(split, stage):
                    run(stage, cfg, hp)
    return hp, records


def export_results(results, settings, rows, histories):
    """Write the analysis inputs only after all requested partitions finish."""
    save_json(settings, results / "best_hparams.json")
    save_json(histories, results / "histories.json")
    tmp = results / "runs.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, results / "runs.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["bench", "search", "core", "ext", "all"])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    args = ap.parse_args()
    results = args.results
    device = get_device(args.device)
    X, Y, names = load_silhouettes(args.data)
    partitions = prepare_partitions(X, Y, device, results)
    stages = ("bench", "search", "core", "ext") if args.stage == "all" else (args.stage,)
    if "bench" in stages:
        if args.stage == "bench" or not (results / "env_info.json").exists():
            stage_bench(X, Y, names, device, results)
        if args.stage == "bench":
            return

    settings, rows, histories = {}, [], {}
    for split in SPLITS:
        for seed in SEEDS:
            key = partition_key(split, seed)
            settings[key], records = run_partition(X, Y, split, seed, partitions[key], device, stages, results)
            for cid, rec in records.items():
                rows.append(rec["row"])
                histories[f"{cid}_s{seed}"] = rec["history"]
            print(f"Completed {key}, {len(rows)} fits so far", flush=True)
    export_results(results, settings, rows, histories)


if __name__ == "__main__":
    main()
