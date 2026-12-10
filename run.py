"""CalTech 101 Silhouettes CNN experiments: benchmark, search, core grid, and extensions."""
import argparse
import copy
import csv
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "caltech101_silhouettes_28.mat"
RESULTS = ROOT / "results"
SPLITS = {"80/10/10": (0.8, 0.1, 0.1), "40/20/40": (0.4, 0.2, 0.4), "10/10/80": (0.1, 0.1, 0.8)}
SEEDS = [0, 1, 2, 3, 4]
CHANNELS = {1: [128], 3: [32, 64, 128]}
RUN_FIELDS = [
    "stage", "config_id", "nb", "activation", "split", "use_bn", "dropout_p", "use_gap",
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


def append_csv_row(row, path, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in fieldnames})


def read_csv_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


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


def make_splits(X, Y, ratios, seed):
    train_r, val_r, test_r = ratios
    assert abs((train_r + val_r + test_r) - 1.0) < 1e-9
    X_tv, X_te, Y_tv, Y_te = train_test_split(X, Y, test_size=test_r, stratify=Y, random_state=seed)
    X_tr, X_va, Y_tr, Y_va = train_test_split(
        X_tv, Y_tv, test_size=val_r / (train_r + val_r), stratify=Y_tv, random_state=seed + 1000
    )
    n_cls = len(np.unique(Y))
    for name, y in (("train", Y_tr), ("val", Y_va), ("test", Y_te)):
        assert len(np.unique(y)) == n_cls, f"{name} split is missing classes"
    return (X_tr, Y_tr), (X_va, Y_va), (X_te, Y_te)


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


def run_experiment(X, Y, stage, cfg, seed, hp, device, evaluate_test=True):
    tr, va, te = make_splits(X, Y, SPLITS[cfg["split"]], seed=seed)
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
    if device.type == "mps":
        torch.mps.synchronize()
    train_time = time.perf_counter() - t0

    test_loss = test_acc = test_bal_acc = float("nan")
    if evaluate_test:
        x_te = torch.from_numpy(te[0]).to(device)
        y_te = torch.from_numpy(te[1]).to(device)
        test_loss, test_acc, test_bal_acc = evaluate(model, x_te, y_te, nn.CrossEntropyLoss())

    cid = cfg.get("config_id") or config_id(
        cfg["nb"], cfg["activation"], cfg["split"],
        use_bn=cfg.get("use_bn", False), dropout_p=cfg.get("dropout_p", 0.0),
        use_gap=cfg.get("use_gap", False), augment=cfg.get("augment", False),
    )
    row = {
        "stage": stage, "config_id": cid, "nb": cfg["nb"], "activation": cfg["activation"],
        "split": cfg["split"], "use_bn": cfg.get("use_bn", False),
        "dropout_p": cfg.get("dropout_p", 0.0), "use_gap": cfg.get("use_gap", False),
        "augment": cfg.get("augment", False), "seed": seed, "num_params": count_params(model),
        "lr": lr, "batch_size": bs, "weight_decay": wd, **info,
        "test_acc": test_acc, "test_bal_acc": test_bal_acc, "test_loss": test_loss,
        "train_time_sec": round(train_time, 2), "device": str(device),
    }
    return row, hist


def stage_bench(X, Y, names, device):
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
    }, RESULTS / "eda_summary.json")

    tr, va, _ = make_splits(X, Y, SPLITS["80/10/10"], seed=0)
    devices = [device] + ([torch.device("cpu")] if device.type != "cpu" else [])
    bench = {}
    for d in devices:
        bench[d.type] = {}
        for nb in (1, 3):
            seed_everything(0)
            m = SilhouetteCNN(nb, "relu").to(d)
            t0 = time.perf_counter()
            fit(m, tr, va, lr=1e-3, weight_decay=0.0, batch_size=64, seed=0,
                min_steps=550, max_steps=550, patience_steps=550)
            if d.type == "mps":
                torch.mps.synchronize()
            bench[d.type][f"nb{nb}_sec_per_epoch"] = round((time.perf_counter() - t0) / 10, 4)

    info = {
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(),
        "selected_device": device.type, "benchmark_epochs": 10, "benchmark_batch_size": 64,
        "benchmark": bench,
    }
    save_json(info, RESULTS / "env_info.json")
    print(json.dumps(info, indent=2), flush=True)


def stage_search(X, Y, device):
    base_hp = {"min_steps": 1200, "patience_steps": 800, "max_steps": 6000, "min_delta": 1e-4}
    csv_path, hist_path = RESULTS / "runs.csv", RESULTS / "histories.json"
    rows = [r for r in read_csv_rows(csv_path) if not r["stage"].startswith("search_")]
    histories = load_json(hist_path, {})

    def run_s(stage, act, lr, bs, wd):
        cid = f"{stage}_nb3_{act}_lr{lr:g}_bs{bs}_wd{wd:g}"
        cfg = {"nb": 3, "activation": act, "split": "80/10/10", "lr": lr,
               "batch_size": bs, "weight_decay": wd, "config_id": cid}
        row, hist = run_experiment(X, Y, stage, cfg, seed=42, hp=base_hp, device=device,
                                   evaluate_test=False)
        rows.append(row)
        histories[f"{cid}_s42"] = hist
        print(f"[{stage}] {act} lr={lr:g} bs={bs} wd={wd:g} -> val_acc={row['best_val_acc']:.4f} "
              f"val_loss={row['best_val_loss']:.4f} ep={row['best_epoch']}/{row['epochs_run']}", flush=True)
        return row

    best_of = lambda rs: max(rs, key=lambda r: (r["best_val_acc"], -r["best_val_loss"]))
    a = best_of([run_s("search_A", "relu", lr, bs, 0.0)
                 for lr in (1e-4, 5e-4, 1e-3, 3e-3) for bs in (32, 64, 128)])
    b = best_of([a] + [run_s("search_B", "relu", a["lr"], a["batch_size"], wd)
                       for wd in (1e-4, 5e-4, 1e-3)])
    c = best_of([run_s("search_C", "sigmoid", lr, b["batch_size"], b["weight_decay"])
                 for lr in (5e-4, 1e-3, 3e-3, 1e-2)])

    save_json(histories, hist_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in RUN_FIELDS})
    os.replace(tmp_csv, csv_path)

    best = base_hp | {
        "batch_size": int(b["batch_size"]), "weight_decay": float(b["weight_decay"]),
        "lr_by_act": {"relu": float(b["lr"]), "sigmoid": float(c["lr"])},
        "optimizer": "Adam", "betas": [0.9, 0.999],
        "search_split": "80/10/10", "search_seed": 42,
    }
    save_json(best, RESULTS / "best_hparams.json")
    print("Selected:", best, flush=True)


def run_grid(X, Y, stage, configs, device):
    hp = load_json(RESULTS / "best_hparams.json")
    if hp is None:
        sys.exit("Run --stage search first.")
    csv_path, hist_path = RESULTS / "runs.csv", RESULTS / "histories.json"
    done = {(r["stage"], r["config_id"], int(r["seed"])) for r in read_csv_rows(csv_path)}
    histories = load_json(hist_path, {})
    total = len(configs) * len(SEEDS)
    for i, cfg in enumerate(configs):
        cid = config_id(**cfg)
        for j, seed in enumerate(SEEDS):
            if (stage, cid, seed) in done:
                continue
            row, hist = run_experiment(X, Y, stage, cfg, seed, hp, device)
            histories[f"{cid}_s{seed}"] = hist
            save_json(histories, hist_path)
            append_csv_row(row, csv_path, RUN_FIELDS)
            print(f"[{i * len(SEEDS) + j + 1}/{total}] {cid} s={seed} "
                  f"acc={row['test_acc']:.4f} bal={row['test_bal_acc']:.4f} "
                  f"ep={row['best_epoch']}/{row['epochs_run']} ({row['steps_run']} st) "
                  f"{row['train_time_sec']:.1f}s", flush=True)


EXT_VARIANTS = [
    dict(nb=3, activation="sigmoid", use_bn=True),
    dict(nb=3, activation="relu", use_bn=True),
    dict(nb=3, activation="relu", dropout_p=0.5),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.5),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.5, augment=True),
    dict(nb=1, activation="relu", dropout_p=0.5),
    dict(nb=1, activation="relu", use_gap=True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["bench", "search", "core", "ext", "all"])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()

    device = get_device()
    X, Y, names = load_silhouettes(args.data)
    stages = ["bench", "search", "core", "ext"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "bench":
            stage_bench(X, Y, names, device)
        elif st == "search":
            stage_search(X, Y, device)
        elif st == "core":
            cfgs = [dict(nb=nb, activation=act, split=s)
                    for s in SPLITS for nb in (1, 3) for act in ("relu", "sigmoid")]
            run_grid(X, Y, "core", cfgs, device)
        elif st == "ext":
            cfgs = [v | {"split": s} for s in ("80/10/10", "10/10/80") for v in EXT_VARIANTS]
            run_grid(X, Y, "ext", cfgs, device)


if __name__ == "__main__":
    main()
