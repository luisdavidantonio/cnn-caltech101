"""Train and evaluate CNNs on Caltech 101 Silhouettes."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "caltech101_silhouettes_28.mat"
DEFAULT_OUT = ROOT / "results"

SPLITS = {
    "80/10/10": (0.8, 0.1, 0.1),
    "40/20/40": (0.4, 0.2, 0.4),
    "10/10/80": (0.1, 0.1, 0.8),
}
CHANNELS = {1: [128], 3: [32, 64, 128]}

EXT_VARIANTS = [
    dict(nb=3, activation="sigmoid", use_bn=True),
    dict(nb=3, activation="relu", use_bn=True),
    dict(nb=3, activation="relu", dropout_p=0.5),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.5),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.5, augment=True),
    dict(nb=1, activation="relu", dropout_p=0.5),
    dict(nb=1, activation="relu", use_gap=True),
]


def get_device(prefer=None):
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path=DEFAULT_DATA):
    path = Path(path)
    if path == DEFAULT_DATA and not path.exists():
        fallback = ROOT.parent / "data" / "caltech101_silhouettes_28.mat"
        if fallback.exists():
            path = fallback
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    mat = scipy.io.loadmat(path)
    # MATLAB stores each 28x28 silhouette column-major; transpose to upright orientation.
    X = np.ascontiguousarray(
        mat["X"].reshape(-1, 28, 28).transpose(0, 2, 1), dtype=np.float32
    )[:, None]
    Y = mat["Y"].ravel().astype(np.int64) - 1
    classnames = [str(c[0]) for c in mat["classnames"].ravel()]
    if X.ndim != 4 or X.shape[1:] != (1, 28, 28):
        raise ValueError(f"Expected image shape (N, 1, 28, 28), got {X.shape}")
    if len(X) != len(Y):
        raise ValueError(f"Mismatched sample counts: X={len(X)}, Y={len(Y)}")
    return X, Y, classnames


def make_splits(X, Y, ratios, seed):
    train_r, val_r, test_r = ratios
    idx = np.arange(len(Y))
    idx_tv, idx_te = train_test_split(
        idx, test_size=test_r, stratify=Y, random_state=seed
    )
    val_frac = val_r / (train_r + val_r)
    idx_tr, idx_va = train_test_split(
        idx_tv, test_size=val_frac, stratify=Y[idx_tv], random_state=seed + 100
    )
    return (X[idx_tr], Y[idx_tr]), (X[idx_va], Y[idx_va]), (X[idx_te], Y[idx_te])


class SilhouetteCNN(nn.Module):
    def __init__(self, nb, activation, use_bn=False, dropout_p=0.0, use_gap=False, num_classes=101):
        super().__init__()
        if nb not in CHANNELS:
            raise ValueError(f"Unsupported nb={nb}; expected one of {list(CHANNELS)}")
        if activation not in ("relu", "sigmoid"):
            raise ValueError(f"Unsupported activation={activation!r}")

        layers = []
        in_ch, size = 1, 28
        for out_ch in CHANNELS[nb]:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True) if activation == "relu" else nn.Sigmoid())
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch, size = out_ch, size // 2
        self.features = nn.Sequential(*layers)

        if use_gap:
            head = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            flat_dim = in_ch
        else:
            head = [nn.Flatten()]
            flat_dim = in_ch * size * size
        if dropout_p > 0.0:
            head.append(nn.Dropout(dropout_p))
        head.append(nn.Linear(flat_dim, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_config_id(nb, activation, split, use_bn=False, dropout_p=0.0, use_gap=False, augment=False):
    cid = f"nb{nb}_{activation}_{split.replace('/', '-')}"
    if use_bn:
        cid += "_bn"
    if dropout_p > 0.0:
        cid += f"_do{dropout_p:g}"
    if use_gap:
        cid += "_gap"
    if augment:
        cid += "_hflip"
    return cid


@torch.no_grad()
def evaluate(model, x, y, criterion, batch_size=512):
    model.eval()
    loss_sum = torch.zeros((), device=y.device)
    preds = []
    for i in range(0, len(y), batch_size):
        xb = x[i:i + batch_size]
        yb = y[i:i + batch_size]
        logits = model(xb)
        loss_sum += criterion(logits, yb).detach() * len(yb)
        preds.append(logits.argmax(dim=1))
    pred = torch.cat(preds)
    acc = (pred == y).float().mean().item()
    bal_acc = float(balanced_accuracy_score(y.cpu().numpy(), pred.cpu().numpy()))
    return loss_sum.item() / len(y), acc, bal_acc


def fit(model, tr, va, lr, weight_decay, batch_size, seed, max_epochs=120, patience=20,
        min_delta=1e-4, augment=False):
    dev = next(model.parameters()).device
    x_tr = torch.from_numpy(tr[0]).to(dev)
    y_tr = torch.from_numpy(tr[1]).to(dev)
    x_va = torch.from_numpy(va[0]).to(dev)
    y_va = torch.from_numpy(va[1]).to(dev)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_loss, best_epoch = -1.0, float("inf"), 0
    best_state = None
    best_es_loss, bad_epochs = float("inf"), 0
    n_train = len(y_tr)

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen).to(dev)
        tr_loss_sum = torch.zeros((), device=dev)
        tr_correct = torch.zeros((), device=dev)
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            if augment:
                flip = torch.rand(len(xb), 1, 1, 1, device=dev) < 0.5
                xb = torch.where(flip, xb.flip(-1), xb)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.detach() * len(yb)
            tr_correct += (logits.detach().argmax(dim=1) == yb).sum()

        tr_loss = tr_loss_sum.item() / n_train
        tr_acc = tr_correct.item() / n_train
        va_loss, va_acc, _ = evaluate(model, x_va, y_va, criterion)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss):
            best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

        if va_loss < best_es_loss - min_delta:
            best_es_loss, bad_epochs = va_loss, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    info = {
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "best_val_loss": best_loss,
    }
    return model, history, info


def run_one(stage, split_name, cfg, parts, seed, lr, batch_size, weight_decay,
            num_classes, device, max_epochs, patience):
    set_seed(seed)
    model = SilhouetteCNN(
        nb=cfg["nb"],
        activation=cfg["activation"],
        use_bn=cfg.get("use_bn", False),
        dropout_p=cfg.get("dropout_p", 0.0),
        use_gap=cfg.get("use_gap", False),
        num_classes=num_classes,
    ).to(device)

    t0 = time.perf_counter()
    model, hist, info = fit(
        model, parts[0], parts[1],
        lr=lr, weight_decay=weight_decay, batch_size=batch_size, seed=seed,
        max_epochs=max_epochs, patience=patience, augment=cfg.get("augment", False),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0

    test_acc = test_bal_acc = test_loss = None
    if stage in ("core", "ext"):
        x_te = torch.from_numpy(parts[2][0]).to(device)
        y_te = torch.from_numpy(parts[2][1]).to(device)
        test_loss, test_acc, test_bal_acc = evaluate(model, x_te, y_te, nn.CrossEntropyLoss())

    cid = cfg.get("config_id") or make_config_id(
        cfg["nb"], cfg["activation"], split_name,
        use_bn=cfg.get("use_bn", False),
        dropout_p=cfg.get("dropout_p", 0.0),
        use_gap=cfg.get("use_gap", False),
        augment=cfg.get("augment", False),
    )
    row = {
        "stage": stage,
        "config_id": cid,
        "split": split_name,
        "nb": cfg["nb"],
        "activation": cfg["activation"],
        "use_bn": cfg.get("use_bn", False),
        "dropout_p": cfg.get("dropout_p", 0.0),
        "use_gap": cfg.get("use_gap", False),
        "augment": cfg.get("augment", False),
        "seed": seed,
        "num_params": count_params(model),
        "lr": lr,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        **info,
        "test_acc": test_acc,
        "test_bal_acc": test_bal_acc,
        "test_loss": test_loss,
        "train_time_sec": round(elapsed, 2),
        "device": str(device),
    }
    print(
        f"[{stage}] {split_name} {cid} s={seed} "
        f"val={info['best_val_acc']:.4f} test={test_acc if test_acc is None else f'{test_acc:.4f}'} "
        f"({elapsed:.1f}s)",
        flush=True,
    )
    return row, hist


def search_hparams(X, Y, split_name, ratios, num_classes, device, max_epochs, patience, tune_seed=42):
    """Run a three-stage hyperparameter search on train and validation splits."""
    tr, va, _ = make_splits(X, Y, ratios, seed=tune_seed)
    rows = []

    def trial(act, lr, bs, wd):
        cid = f"search_{act}_lr{lr:g}_bs{bs}_wd{wd:g}_{split_name.replace('/', '-')}"
        cfg = dict(nb=3, activation=act, config_id=cid)
        row, _ = run_one("search", split_name, cfg, (tr, va), tune_seed, lr, bs, wd,
                         num_classes, device, max_epochs, patience)
        rows.append(row)
        return row

    def best_of(candidates):
        return max(candidates, key=lambda r: (r["best_val_acc"], -r["best_val_loss"]))

    # Stage A: ReLU learning rate x batch size (weight_decay=0)
    a_rows = [trial("relu", lr, bs, 0.0) for lr in (5e-4, 1e-3, 3e-3) for bs in (32, 64, 128)]
    best_a = best_of(a_rows)

    # Stage B: L2 weight decay at winning ReLU lr and batch size
    b_rows = [best_a] + [
        trial("relu", best_a["lr"], best_a["batch_size"], wd) for wd in (1e-4, 5e-4, 1e-3)
    ]
    best_b = best_of(b_rows)

    # Stage C: Sigmoid learning rate at winning batch size and weight decay
    c_rows = [
        trial("sigmoid", lr, best_b["batch_size"], best_b["weight_decay"])
        for lr in (1e-3, 3e-3, 1e-2)
    ]
    best_c = best_of(c_rows)

    selected = {
        "batch_size": best_b["batch_size"],
        "weight_decay": best_b["weight_decay"],
        "lr_relu": best_b["lr"],
        "lr_sigmoid": best_c["lr"],
        "tune_seed": tune_seed,
    }
    return selected, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    parser.add_argument("--stage", choices=["search", "core", "ext", "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    device = get_device(args.device)
    X, Y, classnames = load_data(args.data)
    num_classes = len(classnames)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(Y)} images across {num_classes} classes. Using device: {device}", flush=True)

    hp_path = args.out / "best_hparams.json"
    runs_path = args.out / "runs.csv"
    hist_path = args.out / "histories.json"

    stages = ("search", "core", "ext") if args.stage == "all" else (args.stage,)
    new_rows = []
    histories = {}
    if args.stage != "all" and hist_path.exists():
        histories = json.loads(hist_path.read_text())

    if "search" in stages:
        best_hparams = {}
        for split_name, ratios in SPLITS.items():
            sel, s_rows = search_hparams(
                X, Y, split_name, ratios, num_classes, device, args.max_epochs, args.patience
            )
            best_hparams[split_name] = sel
            new_rows.extend(s_rows)
        hp_path.write_text(json.dumps(best_hparams, indent=2))
    else:
        if not hp_path.exists():
            raise FileNotFoundError(
                f"Missing {hp_path}. Run --stage search (or --stage all) first."
            )
        best_hparams = json.loads(hp_path.read_text())

    for split_name, ratios in SPLITS.items():
        hp = best_hparams[split_name]
        for seed in args.seeds:
            parts = make_splits(X, Y, ratios, seed=seed)
            if "core" in stages:
                for nb in (1, 3):
                    for act in ("relu", "sigmoid"):
                        cfg = dict(nb=nb, activation=act)
                        lr = hp["lr_relu"] if act == "relu" else hp["lr_sigmoid"]
                        row, hist = run_one(
                            "core", split_name, cfg, parts, seed, lr,
                            hp["batch_size"], hp["weight_decay"], num_classes, device,
                            args.max_epochs, args.patience,
                        )
                        new_rows.append(row)
                        histories[f"{row['config_id']}_s{seed}"] = hist
            if "ext" in stages and split_name in ("80/10/10", "10/10/80"):
                for cfg in EXT_VARIANTS:
                    lr = hp["lr_relu"] if cfg["activation"] == "relu" else hp["lr_sigmoid"]
                    row, hist = run_one(
                        "ext", split_name, cfg, parts, seed, lr,
                        hp["batch_size"], hp["weight_decay"], num_classes, device,
                        args.max_epochs, args.patience,
                    )
                    new_rows.append(row)
                    histories[f"{row['config_id']}_s{seed}"] = hist

    new_df = pd.DataFrame(new_rows)
    if args.stage != "all" and runs_path.exists():
        old_df = pd.read_csv(runs_path)
        old_df = old_df[~old_df["stage"].isin(stages)]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df

    out_df.to_csv(runs_path, index=False)
    hist_path.write_text(json.dumps(histories))
    print(f"Saved {len(out_df)} total rows to {runs_path}", flush=True)


if __name__ == "__main__":
    main()
