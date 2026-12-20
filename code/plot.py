"""Summarise experiment results and generate report figures."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train import DEFAULT_DATA, DEFAULT_OUT, SPLITS, load_data

ROOT = Path(__file__).resolve().parent
DEFAULT_FIGS = ROOT / "figures"
SPLIT_ORDER = list(SPLITS.keys())
EXT_SPLITS = ["80/10/10", "10/10/80"]
ACT_LABEL = {"relu": "ReLU", "sigmoid": "Sigmoid"}


def ext_label(config_id, split_name):
    key = config_id.replace(f"_{split_name.replace('/', '-')}", "")
    mapping = {
        "nb3_sigmoid_bn": "3B Sigmoid + BN",
        "nb3_relu_bn": "3B ReLU + BN",
        "nb3_relu_do0.5": "3B ReLU + Dropout",
        "nb3_relu_bn_do0.5": "3B ReLU + BN + Dropout",
        "nb3_relu_bn_do0.5_hflip": "3B ReLU + BN + Dropout + Flips",
        "nb1_relu_do0.5": "1B ReLU + Dropout",
        "nb1_relu_gap": "1B ReLU + GAP",
    }
    return mapping.get(key, key)


def print_paired(label, a_vals, b_vals):
    diff = (a_vals - b_vals) * 100.0
    wins = int((diff > 0).sum())
    n = len(diff)
    sd = diff.std(ddof=1) if n > 1 else 0.0
    print(f"  {label:38s}: {diff.mean():+6.2f} +- {sd:5.2f} pp ({wins}/{n})")


def print_summaries(df, best_hparams, histories):
    print("=== SELECTED HYPERPARAMETERS ===")
    for split_name in SPLIT_ORDER:
        if split_name in best_hparams:
            hp = best_hparams[split_name]
            print(
                f"{split_name:8s} | bs={hp['batch_size']:3d} | wd={hp['weight_decay']:g} | "
                f"lr_relu={hp['lr_relu']:g} | lr_sigmoid={hp['lr_sigmoid']:g} | seed={hp.get('tune_seed', 42)}"
            )

    print("\n=== RUNTIME BY STAGE ===")
    for stage in ("search", "core", "ext"):
        sub = df[df["stage"] == stage]
        if not sub.empty:
            t = sub["train_time_sec"].sum()
            print(f"  {stage:8s}: {len(sub):3d} fits | {t:7.2f}s ({t / 60:.2f} min)")
    tot = df["train_time_sec"].sum()
    print(f"  {'TOTAL':8s}: {len(df):3d} fits | {tot:7.2f}s ({tot / 60:.2f} min)")

    core = df[df["stage"] == "core"].copy()
    if not core.empty:
        print("\n=== CORE RESULTS (mean +- std) ===")
        grp = core.groupby(["split", "nb", "activation"], as_index=False).agg(
            test_m=("test_acc", "mean"), test_s=("test_acc", "std"),
            bal_m=("test_bal_acc", "mean"), bal_s=("test_bal_acc", "std"),
            val_m=("best_val_acc", "mean"), val_s=("best_val_acc", "std"),
            ep_m=("best_epoch", "mean"), run_m=("epochs_run", "mean"),
            sec_m=("train_time_sec", "mean"),
        )
        for split_name in SPLIT_ORDER:
            sub = grp[grp["split"] == split_name]
            for _, r in sub.iterrows():
                print(
                    f"{split_name:8s} | {r.nb} / {ACT_LABEL[r.activation]:7s} | "
                    f"test={r.test_m*100:5.2f} +- {r.test_s*100:4.2f}% | "
                    f"bal={r.bal_m*100:5.2f} +- {r.bal_s*100:4.2f}% | "
                    f"val={r.val_m*100:5.2f} +- {r.val_s*100:4.2f}% | "
                    f"best_ep={r.ep_m:5.1f} | run_ep={r.run_m:5.1f} | sec={r.sec_m:5.1f}"
                )

        print("\n=== PAIRED DIFFERENCES (CORE) ===")
        piv = core.pivot(index=["split", "seed"], columns=["nb", "activation"], values="test_acc")
        for split_name in SPLIT_ORDER:
            if split_name not in piv.index.get_level_values(0):
                continue
            p = piv.loc[split_name]
            print(f"Split {split_name}:")
            print_paired("3B - 1B (ReLU)", p[(3, "relu")].to_numpy(), p[(1, "relu")].to_numpy())
            print_paired("3B - 1B (Sigmoid)", p[(3, "sigmoid")].to_numpy(), p[(1, "sigmoid")].to_numpy())
            print_paired("ReLU - Sigmoid (1B)", p[(1, "relu")].to_numpy(), p[(1, "sigmoid")].to_numpy())
            print_paired("ReLU - Sigmoid (3B)", p[(3, "relu")].to_numpy(), p[(3, "sigmoid")].to_numpy())

        print("\n=== TRAIN ACC AT BEST EPOCH (80/10/10 CORE) ===")
        c80 = core[core["split"] == "80/10/10"]
        for (nb, act), sub in c80.groupby(["nb", "activation"]):
            tr_accs = []
            gaps = []
            for _, row in sub.iterrows():
                h = histories.get(f"{row.config_id}_s{int(row.seed)}")
                if h:
                    tr_a = h["train_acc"][int(row.best_epoch) - 1] * 100.0
                    va_a = h["val_acc"][int(row.best_epoch) - 1] * 100.0
                    tr_accs.append(tr_a)
                    gaps.append(tr_a - va_a)
            if tr_accs:
                print(
                    f"  {nb} / {ACT_LABEL[act]:7s}: train_acc={np.mean(tr_accs):5.1f}% | "
                    f"train-val gap={np.mean(gaps):+5.1f} pp"
                )

    ext = df[df["stage"] == "ext"].copy()
    if not ext.empty:
        print("\n=== EXTENSION RESULTS (mean +- std, paired delta vs baseline) ===")
        all_ce = pd.concat([core, ext], ignore_index=True)
        for split_name in EXT_SPLITS:
            sub = ext[ext["split"] == split_name]
            if sub.empty:
                continue
            piv_s = all_ce[all_ce["split"] == split_name].pivot(
                index="seed", columns="config_id", values="test_acc"
            )
            tag = split_name.replace("/", "-")
            print(f"Split {split_name}:")
            for cid, grp in sub.groupby("config_id"):
                nb = int(grp["nb"].iloc[0])
                act = grp["activation"].iloc[0]
                base_cid = f"nb{nb}_{act}_{tag}"
                vals = grp["test_acc"].to_numpy()
                bvals = piv_s[base_cid].loc[grp["seed"].to_numpy()].to_numpy()
                delta = (vals - bvals) * 100.0
                wins = int((delta > 0).sum())
                print(
                    f"  {ext_label(cid, split_name):30s} | "
                    f"test={vals.mean()*100:5.2f} +- {vals.std(ddof=1)*100:4.2f}% | "
                    f"delta={delta.mean():+6.2f} pp ({wins}/{len(delta)}) | "
                    f"bal={grp['test_bal_acc'].mean()*100:5.2f} +- {grp['test_bal_acc'].std(ddof=1)*100:4.2f}% | "
                    f"best_ep={grp['best_epoch'].mean():4.1f} | sec={grp['train_time_sec'].mean():4.1f}"
                )
            # Key marginal comparisons
            c_bn = f"nb3_relu_{tag}_bn"
            c_bndo = f"nb3_relu_{tag}_bn_do0.5"
            c_flip = f"nb3_relu_{tag}_bn_do0.5_hflip"
            if c_bn in piv_s and c_bndo in piv_s:
                print_paired("  [marginal] BN+Dropout - BN", piv_s[c_bndo].to_numpy(), piv_s[c_bn].to_numpy())
            if c_bndo in piv_s and c_flip in piv_s:
                print_paired("  [marginal] Flips - (BN+Dropout)", piv_s[c_flip].to_numpy(), piv_s[c_bndo].to_numpy())


def plot_dataset(data_path, out_dir):
    try:
        X, Y, names = load_data(data_path)
    except FileNotFoundError:
        print(f"Skipping fig0_dataset.pdf (dataset not found at {data_path})")
        return
    preferred = ["elephant", "chair", "bonsai", "starfish", "umbrella", "scorpion"]
    name_to_idx = {n.lower(): i for i, n in enumerate(names)}
    selected = [name_to_idx[p] for p in preferred if p in name_to_idx]
    if len(selected) < 6:
        print("Skipping fig0_dataset.pdf (fewer than 6 expected class names found)")
        return

    fig, axes = plt.subplots(1, 6, figsize=(5.4, 1.0))
    for ax, cls_idx in zip(axes, selected):
        sample_idx = int(np.flatnonzero(Y == cls_idx)[0])
        ax.imshow(X[sample_idx, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(names[cls_idx], fontsize=8, pad=3)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.08, left=0.01, right=0.99, top=0.78, bottom=0.02)
    fig.savefig(out_dir / "fig0_dataset.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_core_accuracy(df, out_dir):
    core = df[df["stage"] == "core"]
    if core.empty:
        return
    models = [(1, "relu"), (1, "sigmoid"), (3, "relu"), (3, "sigmoid")]
    x = np.arange(len(SPLIT_ORDER))
    width = 0.19

    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    colors = ["tab:blue", "tab:purple", "tab:green", "tab:orange"]
    for i, ((nb, act), col) in enumerate(zip(models, colors)):
        means, stds = [], []
        for split_name in SPLIT_ORDER:
            vals = core[(core["split"] == split_name) & (core["nb"] == nb) & (core["activation"] == act)]["test_acc"]
            means.append(vals.mean() * 100 if len(vals) else 0.0)
            stds.append(vals.std(ddof=1) * 100 if len(vals) > 1 else 0.0)
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2.5, color=col,
               label=f"{nb} block{'s' if nb > 1 else ''}, {ACT_LABEL[act]}")

    ax.set_xticks(x, SPLIT_ORDER, fontsize=8.5)
    ax.set_ylabel("Test accuracy (%)", fontsize=8.5)
    ax.set_xlabel("Train / validation / test split", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout(pad=0.35)
    fig.savefig(out_dir / "fig1_core_accuracy.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def mean_curve(histories, prefix, metric, seeds):
    series = {}
    for s in seeds:
        key = f"{prefix}_s{s}"
        if key in histories:
            series[s] = pd.Series(histories[key][metric])
    if not series:
        return None, None, None
    frame = pd.DataFrame(series)
    min_active = min(3, len(series))
    frame = frame[frame.count(axis=1) >= min_active]
    epochs = frame.index.to_numpy() + 1
    return epochs, frame.mean(axis=1).to_numpy(), frame.std(axis=1).fillna(0.0).to_numpy()


def plot_learning_curves(df, histories, out_dir):
    core80 = df[(df["stage"] == "core") & (df["split"] == "80/10/10")]
    if core80.empty:
        return
    seeds = sorted(core80["seed"].unique().tolist())

    panels = [
        ("(a) Activation effect on accuracy", "acc", [(3, "relu"), (3, "sigmoid")]),
        ("(b) Activation effect on loss", "loss", [(3, "relu"), (3, "sigmoid")]),
        ("(c) Depth effect on accuracy", "acc", [(1, "relu"), (3, "relu")]),
        ("(d) Depth effect on loss", "loss", [(1, "relu"), (3, "relu")]),
    ]
    colors = {(1, "relu"): "tab:blue", (3, "relu"): "tab:green", (3, "sigmoid"): "tab:orange"}

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.9))
    for ax, (title, metric, cfgs) in zip(axes.ravel(), panels):
        scale = 100.0 if metric == "acc" else 1.0
        for nb, act in cfgs:
            prefix = f"nb{nb}_{act}_80-10-10"
            col = colors[(nb, act)]
            for part, ls in (("train", "--"), ("val", "-")):
                ep, m, sd = mean_curve(histories, prefix, f"{part}_{metric}", seeds)
                if ep is None:
                    continue
                ax.plot(ep, m * scale, ls, color=col, lw=1.3 if part == "val" else 1.0,
                        label=f"{nb}B {ACT_LABEL[act]} ({part})")
                lo = np.maximum(m - sd, 1e-4) if metric == "loss" else m - sd
                ax.fill_between(ep, lo * scale, (m + sd) * scale, color=col, alpha=0.15, lw=0)
        ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=4)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("Accuracy (%)" if metric == "acc" else "Cross-entropy loss", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if metric == "loss":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 102)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=6.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
                  loc="lower right" if metric == "acc" else "upper right")

    fig.tight_layout(h_pad=0.9, w_pad=1.2, pad=0.3)
    fig.savefig(out_dir / "fig2_learning_curves.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_extensions(df, out_dir):
    ext = df[df["stage"] == "ext"]
    core = df[df["stage"] == "core"]
    if ext.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    order = [
        "1B ReLU + GAP",
        "1B ReLU + Dropout",
        "3B Sigmoid + BN",
        "3B ReLU + Dropout",
        "3B ReLU + BN + Dropout + Flips",
        "3B ReLU + BN + Dropout",
        "3B ReLU + BN",
    ]
    for ax, split_name in zip(axes, EXT_SPLITS):
        sub = ext[ext["split"] == split_name]
        if sub.empty:
            ax.set_visible(False)
            continue
        grp = sub.groupby("config_id", as_index=False).agg(
            mean=("test_acc", "mean"), std=("test_acc", "std")
        )
        grp["label"] = grp["config_id"].apply(lambda c: ext_label(c, split_name))
        grp["rank"] = grp["label"].apply(lambda l: order.index(l) if l in order else -1)
        grp = grp.sort_values(["rank", "mean"], ascending=True)
        y = np.arange(len(grp))
        ax.barh(y, grp["mean"] * 100, xerr=grp["std"].fillna(0.0) * 100,
                capsize=2.5, color="teal", height=0.65)
        ax.set_yticks(y, grp["label"], fontsize=7.5)
        ax.set_xlabel("Test accuracy (%)", fontsize=8)
        ax.set_title(f"Extensions on {split_name}", fontsize=9, fontweight="bold", pad=5)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        base3r = core[(core["split"] == split_name) & (core["nb"] == 3) & (core["activation"] == "relu")]["test_acc"]
        if not base3r.empty:
            ax.axvline(base3r.mean() * 100, color="tab:red", linestyle="--", linewidth=1.1,
                       label=f"3B ReLU baseline ({base3r.mean()*100:.1f}%)")
            ax.legend(fontsize=7, frameon=True, facecolor="white", edgecolor="none",
                      framealpha=0.9, loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

    fig.tight_layout(w_pad=1.2, pad=0.3)
    fig.savefig(out_dir / "fig3_extensions.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGS)
    args = parser.parse_args()

    df = pd.read_csv(args.results / "runs.csv")
    histories = json.loads((args.results / "histories.json").read_text())
    best_hparams = json.loads((args.results / "best_hparams.json").read_text())

    print_summaries(df, best_hparams, histories)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_dataset(args.data, args.out)
    plot_core_accuracy(df, args.out)
    plot_learning_curves(df, histories, args.out)
    plot_extensions(df, args.out)
    print(f"\nSaved figures to {args.out}")


if __name__ == "__main__":
    main()
