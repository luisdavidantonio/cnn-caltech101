import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import SPLITS, load_silhouettes, make_loaders, make_stratified_splits
from src.models import SilhouetteCNN
from src.train import fit
from src.utils import FIGURES, RESULTS, env_info, get_device, save_json, seed_everything

BENCH_EPOCHS = 10
WANTED = ["elephant", "chair", "airplanes", "bonsai", "butterfly", "camera", "dolphin",
          "guitar", "helicopter", "motorbikes", "scorpion", "starfish", "umbrella",
          "watch", "faces", "leopards"]


def sample_grid(X, Y, names):
    picks = []
    for w in WANTED:
        for i, n in enumerate(names):
            if w in n.lower() and i not in picks:
                picks.append(i)
                break
    picks = (picks + [i for i in range(101) if i not in picks])[:16]
    fig, axes = plt.subplots(4, 4, figsize=(6.5, 7))
    for ax, c in zip(axes.ravel(), picks):
        ax.imshow(X[np.flatnonzero(Y == c)[0], 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(names[c], fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_samples.png", dpi=200)
    plt.close(fig)


def class_dist(Y, names):
    counts = np.bincount(Y, minlength=101)
    order = np.argsort(counts)[::-1]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.bar(range(101), counts[order], color="#4c72b0", width=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("Class (sorted by frequency)")
    ax.set_ylabel("# images (log)")
    ax.set_xlim(-1, 101)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_class_dist.pdf")
    fig.savefig(FIGURES / "eda_class_dist.png", dpi=300)
    plt.close(fig)
    return counts, order


def benchmark(X, Y, device):
    splits = make_stratified_splits(X, Y, *SPLITS["80/10/10"], seed=0)
    out = {}
    for nb in (1, 3):
        seed_everything(0)
        tr, va, _ = make_loaders(splits, 64, 0, device)
        model = SilhouetteCNN(nb, "relu").to(device)
        t0 = time.perf_counter()
        fit(model, tr, va, lr=1e-3, weight_decay=0.0, max_epochs=BENCH_EPOCHS,
            min_epochs=BENCH_EPOCHS)
        if device.type == "mps":
            torch.mps.synchronize()
        out[f"nb{nb}_sec_per_epoch"] = (time.perf_counter() - t0) / BENCH_EPOCHS
    return out


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    X, Y, names = load_silhouettes()
    sample_grid(X, Y, names)
    counts, order = class_dist(Y, names)

    save_json({
        "n_images": int(len(Y)), "image_shape": list(X.shape[1:]), "n_classes": 101,
        "pixel_values": sorted(float(v) for v in np.unique(X)),
        "encoding": "object=0, background=1", "mean_object_fraction": float(1 - X.mean()),
        "class_count_min": int(counts.min()), "class_count_median": float(np.median(counts)),
        "class_count_max": int(counts.max()),
        "largest_classes": {names[i]: int(counts[i]) for i in order[:5]},
        "smallest_classes": {names[i]: int(counts[i]) for i in order[-5:]},
        "split_sizes": {
            s: [len(p[1]) for p in make_stratified_splits(X, Y, *r, seed=0)]
            for s, r in SPLITS.items()
        },
        "min_class_count_per_split_seed0": {
            s: [int(np.bincount(p[1], minlength=101).min())
                for p in make_stratified_splits(X, Y, *r, seed=0)]
            for s, r in SPLITS.items()
        },
    }, RESULTS / "eda_summary.json")

    devices = [get_device()]
    if devices[0].type != "cpu":
        devices.append(torch.device("cpu"))
    bench = {d.type: benchmark(X, Y, d) for d in devices}
    main_dev = devices[0].type
    # Rough projection assuming ~60 epochs average per run
    per_run = {nb: bench[main_dev][f"nb{nb}_sec_per_epoch"] * 60 for nb in (1, 3)}
    info = env_info() | {
        "selected_device": main_dev, "benchmark_epochs": BENCH_EPOCHS,
        "benchmark_split": "80/10/10", "benchmark_batch_size": 64, "benchmark": bench,
        "projected_core_grid_hours_80pct_data": round(30 * (per_run[1] + per_run[3]) / 3600, 2),
    }
    save_json(info, RESULTS / "env_info.json")
    print(info)


if __name__ == "__main__":
    main()
