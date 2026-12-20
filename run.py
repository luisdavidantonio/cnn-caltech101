"""Generate the grouped splits, tune on validation and evaluate each final CNN once."""
import base64
import copy
import csv
import hashlib
import io
import json
import lzma
import math
import platform
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

SPLITS = {"80/10/10": (0.8, 0.1, 0.1), "40/20/40": (0.4, 0.2, 0.4), "10/10/80": (0.1, 0.1, 0.8)}
SEEDS = range(5)
BUDGET = dict(min_steps=1200, patience_steps=800, max_steps=6000, min_delta=1e-4)
FIELDS = ("train_loss", "train_acc", "val_loss", "val_acc")


def get_device(prefer=None):
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unpack(payload):
    """Read the notebook's compressed arrays without executing notebook code."""
    raw = lzma.decompress(base64.b64decode(payload))
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return dict(data)


def decode(data):
    images = np.unpackbits(data["pixels"]).reshape(-1, 1, 28, 28).transpose(0, 1, 3, 2)
    return np.ascontiguousarray(images, dtype=np.float32), data["labels"].astype(np.int64), data["classes"].tolist()


def partition_key(split, seed):
    return f"{split.replace('/', '-')}_s{seed}"


def image_groups(X, Y):
    if not np.all((X == 0) | (X == 1)):
        raise ValueError("Expected binary images")
    groups = defaultdict(list)
    for i, key in enumerate(np.packbits(X.astype(np.uint8).reshape(len(Y), -1), axis=1)):
        groups[key.tobytes()].append(i)
    if any(len(g) > 1 and len(set(Y[g])) > 1 for g in groups.values()):
        raise ValueError("Identical images have conflicting labels")
    return list(groups.values())


def one_pixel_groups(X):
    """Connect all observed patterns separated by one bit, including any exact copies."""
    packed = np.packbits(X.reshape(len(X), -1).astype(np.uint8), axis=1)
    return _components(tuple(int.from_bytes(row.tobytes(), "big") for row in packed))


@lru_cache(maxsize=2)
def _components(keys):
    rows = defaultdict(list)
    for i, key in enumerate(keys):
        rows[key].append(i)
    max_bits = max(rows, default=0).bit_length()
    unseen = set(rows)
    components = []
    for key in rows:
        if key not in unseen:
            continue
        unseen.remove(key)
        group = [key]
        for pattern in group:
            for bit in range(max_bits):
                neighbour = pattern ^ (1 << bit)
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    group.append(neighbour)
        if len(group) > 1:
            components.append(tuple(i for pattern in group for i in rows[pattern]))
    return tuple(components)


def keep_together(ids, Y, groups, near, rng):
    """Repair only separated components using same-class swaps with unrelated singletons."""
    protected = {i for g in groups if len(g) > 1 for i in g}
    protected.update(i for g in near for i in g)
    positions = {i: (part, j) for part, rows in enumerate(ids) for j, i in enumerate(rows)}
    for g in near:
        dst, _ = positions[rng.choice(g)]
        for i in g:
            src, j = positions[i]
            if src == dst:
                continue
            candidates = [k for k, row in enumerate(ids[dst]) if Y[row] == Y[i] and row not in protected]
            if not candidates:
                raise ValueError("No same-class singleton available to keep near duplicates together")
            k = rng.choice(candidates)
            ids[src][j], ids[dst][k] = ids[dst][k], ids[src][j]


def stratified_counts(counts, n, seed):
    """Proportional allocation with seeded ties for the remaining places."""
    rng = np.random.RandomState(seed)
    shares = counts / counts.sum() * n
    sizes = np.floor(shares).astype(int)
    fractions = shares - sizes
    for fraction in np.unique(fractions)[::-1]:
        left = n - sizes.sum()
        if not left:
            break
        tied = np.flatnonzero(fractions == fraction)
        sizes[rng.choice(tied, min(left, len(tied)), replace=False)] += 1
    return sizes


def split_indices(X, Y, ratios, seed, groups=None):
    """Assign duplicates together, then restore exact sizes using singletons."""
    train, val, test = ratios
    counts = np.bincount(Y)
    n = len(Y) - math.ceil(len(Y) * test)
    tv = stratified_counts(counts, n, seed)
    tr = stratified_counts(tv, n - math.ceil(n * (val / (train + val))), seed + 1000)
    target = np.column_stack((tr, tv - tr, counts - tv))
    groups = image_groups(X, Y) if groups is None else groups
    singles = defaultdict(list)
    fixed = np.zeros_like(target)
    parts = [[], [], []]
    rng = np.random.default_rng(seed)
    for g in sorted(groups, key=len, reverse=True):
        c = Y[g[0]]
        if len(g) == 1:
            singles[c].append(g[0])
            continue
        room = target[c] - fixed[c]
        fits = np.flatnonzero(room >= len(g))
        if len(fits):
            j = rng.choice(fits, p=room[fits] / room[fits].sum())
        else:
            j = rng.choice(np.flatnonzero(room == room.max()))
        parts[j].extend(g)
        fixed[c, j] += len(g)

    # A large duplicate group may exceed its class quota. Keep every class represented.
    sizes, floor = np.maximum(fixed, target), np.maximum(fixed, 1)
    for c in np.flatnonzero(sizes.sum(1) > counts):
        while sizes[c].sum() > counts[c]:
            eligible = np.flatnonzero(sizes[c] > floor[c])
            errors = (sizes[c] - target[c])[eligible]
            sizes[c, rng.choice(eligible[errors == errors.max()])] -= 1
    while (delta := (sizes - target).sum(0)).any():
        src, dst = delta.argmax(), delta.argmin()
        eligible = np.flatnonzero(sizes[:, src] > floor[:, src])
        errors = (sizes - target)[eligible]
        cost = errors[:, dst] - errors[:, src]
        c = rng.choice(eligible[cost == cost.min()])
        sizes[c, src] -= 1
        sizes[c, dst] += 1

    for c, quotas in enumerate(sizes - fixed):
        pool = rng.permutation(singles[c]).astype(int)
        for part, ids in zip(parts, np.split(pool, quotas.cumsum()[:-1])):
            part.extend(ids.tolist())
    ids = tuple(rng.permutation(p) for p in parts)
    near = one_pixel_groups(X)
    keep_together(ids, Y, groups, near, rng)
    validate_partition(ids, Y, groups + list(near))
    return ids


def validate_partition(ids, Y, groups):
    if not np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(Y))):
        raise ValueError("Overlapping or missing rows")
    subset = np.empty(len(Y), dtype=int)
    for j, part in enumerate(ids):
        if len(np.unique(Y[part])) != len(np.unique(Y)):
            raise ValueError("Missing classes")
        subset[part] = j
    if any(len(g) > 1 and np.any(subset[list(g)] != subset[g[0]]) for g in groups):
        raise ValueError("Duplicate images crossed subsets")


def make_splits(X, Y, ratios, seed):
    return tuple((X[i], Y[i]) for i in split_indices(X, Y, ratios, seed))


def SilhouetteCNN(nb, activation, use_bn=False, dropout_p=0., use_gap=False, num_classes=101):
    if nb not in (1, 3) or activation not in ("relu", "sigmoid"):
        raise ValueError("Choose 1 or 3 blocks and relu or sigmoid")
    layers, channels, side = [], 1, 28
    for filters in ([128] if nb == 1 else [32, 64, 128]):
        layers.append(nn.Conv2d(channels, filters, 3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(filters))
        layers += [nn.ReLU(inplace=True) if activation == "relu" else nn.Sigmoid(), nn.MaxPool2d(2)]
        channels, side = filters, side // 2
    if use_gap:
        layers.append(nn.AdaptiveAvgPool2d(1))
        side = 1
    layers.append(nn.Flatten())
    if dropout_p:
        layers.append(nn.Dropout(dropout_p))
    return nn.Sequential(*layers, nn.Linear(channels * side * side, num_classes))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def iter_batches(x, y, batch_size, shuffle=False, generator=None):
    if shuffle:
        for i in torch.randperm(len(y), generator=generator).to(x.device).split(batch_size):
            yield x[i], y[i]
    else:
        yield from zip(x.split(batch_size), y.split(batch_size))


@torch.no_grad()
def evaluate(model, x, y, criterion, batch_size=1024):
    model.eval()
    total, predictions = 0., []
    for xb, yb in iter_batches(x, y, batch_size):
        logits = model(xb)
        total += criterion(logits, yb).item() * len(yb)
        predictions.append(logits.argmax(1))
    correct = torch.cat(predictions) == y
    labels = y.cpu().numpy()
    counts = np.bincount(labels)
    hits = np.bincount(labels[correct.cpu().numpy()], minlength=len(counts))
    balanced = (hits[counts > 0] / counts[counts > 0]).mean()
    return total / len(y), correct.float().mean().item(), float(balanced)


def random_flips(x):
    # Skip near-symmetric shapes. Eligibility depends only on the training image.
    mirror = x.flip(-1)
    changed = (mirror != x).float().sum(dim=(1, 2, 3), keepdim=True)
    flip = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip & (changed > 8), mirror, x)


def train_one_epoch(model, x, y, batch_size, criterion, optimizer, generator, augment=False):
    model.train()
    loss_sum = torch.zeros((), device=x.device)
    correct = torch.zeros_like(loss_sum)
    for xb, yb in iter_batches(x, y, batch_size, True, generator):
        if augment:
            xb = random_flips(xb)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(yb)
        correct += (logits.detach().argmax(1) == yb).sum()
    return loss_sum.item() / len(y), correct.item() / len(y), math.ceil(len(y) / batch_size)


def tensors(pair, device):
    return tuple(torch.as_tensor(a, device=device) for a in pair)


def fit(model, tr, va, lr, weight_decay, batch_size, seed, augment=False,
        min_steps=1200, patience_steps=800, max_steps=6000, min_delta=1e-4):
    device = next(model.parameters()).device
    train, valid = tensors(tr, device), tensors(va, device)
    steps = math.ceil(len(tr[1]) / batch_size)
    patience = max(10, math.ceil(patience_steps / steps))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in FIELDS}
    best, lowest, last = (-1., -math.inf), math.inf, 0
    for epoch in range(1, math.ceil(max_steps / steps) + 1):
        loss, acc, _ = train_one_epoch(model, *train, batch_size, criterion, optimizer, generator, augment)
        val_loss, val_acc, _ = evaluate(model, *valid, criterion)
        for field, value in zip(FIELDS, (loss, acc, val_loss, val_acc)):
            hist[field].append(value)
        # Accuracy selects the checkpoint. Loss independently controls patience.
        if (val_acc, -val_loss) > best:
            best, best_epoch = (val_acc, -val_loss), epoch
            weights = copy.deepcopy(model.state_dict())
        if val_loss < lowest - min_delta:
            lowest, last = val_loss, epoch
        if epoch * steps >= min_steps and epoch - last >= patience:
            break
    model.load_state_dict(weights)
    return model, hist, dict(steps_run=epoch * steps, epochs_run=epoch, best_epoch=best_epoch,
                             best_val_acc=best[0], best_val_loss=-best[1])


def config_id(nb, activation, split, use_bn=False, dropout_p=0., use_gap=False, augment=False):
    suffix = "".join(name for name, enabled in [("_bn", use_bn), (f"_do{dropout_p:g}", dropout_p),
                                                ("_gap", use_gap), ("_hflip", augment)] if enabled)
    return f"nb{nb}_{activation}_{split.replace('/', '-')}{suffix}"


def grid(split, stage):
    if stage == "core":
        return [dict(nb=n, activation=a, split=split) for n in (1, 3) for a in ("relu", "sigmoid")]
    if stage != "ext" or split == "40/20/40":
        return []
    relu = dict(nb=3, activation="relu", split=split)
    return [dict(relu, activation="sigmoid", use_bn=True), dict(relu, use_bn=True),
            dict(relu, dropout_p=.5), dict(relu, use_bn=True, dropout_p=.5),
            dict(relu, use_bn=True, dropout_p=.5, augment=True),
            dict(relu, nb=1, dropout_p=.5), dict(relu, nb=1, use_gap=True)]


def select_settings(split, run):
    """Only training and validation scores enter the three-stage search."""
    def trial(stage, activation, lr, bs, wd):
        cid = f"{stage}_{config_id(3, activation, split)}_lr{lr:g}_bs{bs}_wd{wd:g}"
        cfg = dict(nb=3, activation=activation, split=split, lr=lr, batch_size=bs, weight_decay=wd)
        return run(stage, dict(cfg, config_id=cid), BUDGET)

    def winner(rows):
        return max(rows, key=lambda r: (r["best_val_acc"], -r["best_val_loss"]))

    a = winner([trial("search_A", "relu", lr, bs, 0.)
                for lr in (1e-4, 5e-4, 1e-3, 3e-3) for bs in (32, 64, 128)])
    b = winner([a] + [trial("search_B", "relu", a["lr"], a["batch_size"], wd)
                      for wd in (1e-4, 5e-4, 1e-3)])
    c = winner([trial("search_C", "sigmoid", lr, b["batch_size"], b["weight_decay"])
                for lr in (5e-4, 1e-3, 3e-3, 1e-2)])
    return dict(BUDGET, batch_size=b["batch_size"], weight_decay=b["weight_decay"],
                lr_by_act={"relu": b["lr"], "sigmoid": c["lr"]}, optimizer="Adam", betas=[0.9, 0.999])


def configuration(cfg, hp):
    defaults = dict(use_bn=False, dropout_p=0., use_gap=False, augment=False)
    if "config_id" in cfg:
        return defaults | cfg
    return dict(defaults | cfg, config_id=config_id(**cfg), lr=hp["lr_by_act"][cfg["activation"]],
                batch_size=hp["batch_size"], weight_decay=hp["weight_decay"])


def run_experiment(parts, stage, cfg, seed, hp, device):
    row = configuration(cfg, hp)
    torch.manual_seed(seed)
    model = SilhouetteCNN(row["nb"], row["activation"], row["use_bn"], row["dropout_p"], row["use_gap"]).to(device)
    start = time.perf_counter()
    model, hist, info = fit(model, *parts[:2], row["lr"], row["weight_decay"], row["batch_size"],
                            seed, augment=row["augment"], **{k: hp[k] for k in BUDGET})
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()
    elapsed = time.perf_counter() - start
    loss = acc = balanced = None
    if stage in ("core", "ext"):
        loss, acc, balanced = evaluate(model, *tensors(parts[2], device), nn.CrossEntropyLoss())
    row.update(info, stage=stage, partition=partition_key(cfg["split"], seed), seed=seed,
               num_params=count_params(model), test_loss=loss, test_acc=acc, test_bal_acc=balanced,
               train_time_sec=round(elapsed, 2), device=str(device))
    return row, hist


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def load_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def run_partition(X, Y, split, seed, indices, device, stages, results):
    key = partition_key(split, seed)
    journal = results / "journals" / f"{key}.json"
    records = load_json(journal, {})
    parts = [(X[i], Y[i]) for i in indices[:2]]

    def run(stage, cfg, hp):
        cid = cfg.get("config_id") or config_id(**cfg)
        if cid not in records:
            row, history = run_experiment(parts, stage, cfg, seed, hp, device)
            records[cid] = dict(row=row, history=history, hp=hp)
            save_json(records, journal)
        rec = records[cid]
        if rec["hp"] != hp or rec["row"]["partition"] != key or rec["row"]["stage"] != stage:
            raise ValueError(f"Incompatible cached run {key} {cid}")
        return rec["row"]

    hp = select_settings(split, run)
    parts.append((X[indices[2]], Y[indices[2]]))
    for stage in ("core", "ext"):
        if stage in stages:
            for cfg in grid(split, stage):
                run(stage, cfg, hp)
    return hp, records


def benchmark_epoch(model, tr, va, device, epochs=10, batch=64):
    budget = epochs * math.ceil(len(tr[1]) / batch)
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()
    start = time.perf_counter()
    _, _, info = fit(model, tr, va, 1e-3, 0., batch, 0, min_steps=budget, max_steps=budget)
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()
    actual = info["epochs_run"]
    return round((time.perf_counter() - start) / actual, 4), actual


def benchmark(X, Y, device):
    tr, va, _ = make_splits(X, Y, SPLITS["80/10/10"], 0)
    timings = {}
    for d in dict.fromkeys([device, torch.device("cpu")]):
        times = timings[d.type] = {}
        for nb in (1, 3):
            torch.manual_seed(0)
            model = SilhouetteCNN(nb, "relu").to(d)
            seconds, epochs = benchmark_epoch(model, tr, va, d)
            times[f"nb{nb}_sec_per_epoch"], times[f"nb{nb}_epochs"] = seconds, epochs
            print(f"{d} · {nb} block(s) · {seconds} s/epoch over {epochs} epochs")
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                selected_device=device.type, benchmark=timings)


def partitions(X, Y, groups):
    return {partition_key(s, seed): [i.tolist() for i in split_indices(X, Y, r, seed, groups)]
            for s, r in SPLITS.items() for seed in SEEDS}


def prepare_partitions(X, Y, device, results):
    groups = image_groups(X, Y)
    manifest = dict(script_sha256=source_hash(), data_sha256=hashlib.sha256(X.tobytes() + Y.tobytes()).hexdigest(),
                    device=str(device), torch=str(torch.__version__), budget=BUDGET, distinct_images=len(groups),
                    duplicate_sizes=sorted(len(g) for g in groups if len(g) > 1),
                    one_pixel_groups=[list(g) for g in one_pixel_groups(X)], flip_min_changed_pixels=9,
                    partition_order=["train", "validation", "test"], partitions=partitions(X, Y, groups))
    path = results / "partitions.json"
    if path.exists():
        if load_json(path) != manifest:
            raise ValueError("Incompatible experiment. Choose a new results directory.")
    elif results.exists() and any(results.iterdir()):
        raise ValueError("Choose an empty results directory.")
    else:
        save_json(manifest, path)
    return manifest["partitions"]


def train(X, Y, names, device, stage, results):
    indices = prepare_partitions(X, Y, device, results)
    if stage == "bench" or (stage == "all" and not (results / "env_info.json").exists()):
        save_json(benchmark(X, Y, device), results / "env_info.json")
        counts = np.bincount(Y)
        save_json(dict(n_images=len(Y), n_classes=len(names), image_shape=list(X.shape[1:]),
                       class_counts=dict(zip(names, counts.tolist())), mean_object_fraction=float(1 - X.mean()),
                       split_sizes={s: list(map(len, indices[partition_key(s, 0)])) for s in SPLITS}),
                  results / "eda_summary.json")
    if stage == "bench":
        return
    stages = ("core", "ext") if stage == "all" else (stage,)
    settings, rows, histories = {}, [], {}
    for split in SPLITS:
        for seed in SEEDS:
            key = partition_key(split, seed)
            settings[key], records = run_partition(X, Y, split, seed, indices[key], device, stages, results)
            for cid, record in records.items():
                rows.append(record["row"])
                histories[f"{cid}_s{seed}"] = record["history"]
            print(f"{key} · {len(rows)} fits complete", flush=True)
    save_json(settings, results / "best_hparams.json")
    save_json(histories, results / "histories.json")
    tmp = results / "runs.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(results / "runs.csv")


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data/caltech101_silhouettes_28.mat"
RESULTS = ROOT / "results/grouped"


def source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def notebook_data():
    """Only parse the literal bytes in the notebook's data cells."""
    import ast
    cells = load_json(ROOT / "cnn_caltech101.ipynb")["cells"]
    blocks = [ast.literal_eval(ast.parse("".join(c["source"])).body[0].value)
              for c in cells if c.get("id", "").startswith("data-part-")]
    return unpack(b"".join(blocks))


def load_silhouettes(path=DEFAULT_DATA):
    """Use a supplied MATLAB file, or the notebook's data on a clean checkout."""
    path = Path(path)
    if path == DEFAULT_DATA and not path.exists():
        return decode(notebook_data())
    from scipy.io import loadmat
    d = loadmat(path)
    images = d["X"].reshape(-1, 28, 28).transpose(0, 2, 1)
    X = np.ascontiguousarray(images, dtype=np.float32)[:, None]
    Y = d["Y"].ravel().astype(np.int64) - 1
    assert X.shape == (8671, 1, 28, 28) and np.array_equal(np.unique(Y), np.arange(101))
    return X, Y, [str(c[0]) for c in d["classnames"].ravel()]


def arguments(description, training=False):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--results", type=Path, default=ROOT / "results/reproduction" if training else RESULTS)
    if training:
        parser.add_argument("--stage", choices=["bench", "search", "core", "ext", "all"], required=True)
        parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments(__doc__, training=True)
    train(*load_silhouettes(args.data), get_device(args.device), args.stage, args.results)
