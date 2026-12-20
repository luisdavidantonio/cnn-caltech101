"""Build figures and tables only from a complete, verified evaluation."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from run import DEFAULT_DATA, RESULTS, SEEDS, SPLITS, SilhouetteCNN, count_params, load_silhouettes, partition_key
from verify_results import verify

REPORT = Path(__file__).resolve().parent / "report"
FIGURES = REPORT / "figures"
TABLES = REPORT / "tables"

PALETTE = ["#30689a", "#9d5074", "#047864", "#c25421"]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CORE = [(1, "relu"), (1, "sigmoid"), (3, "relu"), (3, "sigmoid")]
ACT = {"relu": "ReLU", "sigmoid": "Sigmoid"}
EXT_SPLITS = ["80/10/10", "10/10/80"]
EXT_ROWS = [
    ("3 / Sigmoid", (3, "sigmoid", False, 0.0, False, False), [
        ("BN", (3, "sigmoid", True, 0.0, False, False)),
    ]),
    ("3 / ReLU", (3, "relu", False, 0.0, False, False), [
        ("BN", (3, "relu", True, 0.0, False, False)),
        ("Dropout", (3, "relu", False, 0.5, False, False)),
        ("BN + dropout", (3, "relu", True, 0.5, False, False)),
        ("BN + dropout + flips", (3, "relu", True, 0.5, False, True)),
    ]),
    ("1 / ReLU", (1, "relu", False, 0.0, False, False), [
        ("Dropout", (1, "relu", False, 0.5, False, False)),
        ("GAP", (1, "relu", False, 0.0, True, False)),
    ]),
]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def pm(m, s, scale=100, fmt=".1f"):
    return f"{m * scale:{fmt}} $\\pm$ {s * scale:{fmt}}"


def save_fig(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03,
                metadata={"CreationDate": None})
    plt.close(fig)


def write_tex(name, body):
    (TABLES / f"{name}.tex").write_text(body)


def summarize(df, keys):
    return df.groupby(keys).agg(
        test_m=("test_acc", "mean"), test_s=("test_acc", "std"),
        bal_m=("test_bal_acc", "mean"), bal_s=("test_bal_acc", "std"),
        val_m=("best_val_acc", "mean"), val_s=("best_val_acc", "std"),
        best_ep=("best_epoch", "mean"), steps=("steps_run", "mean"),
        time=("train_time_sec", "mean"), n=("seed", "count"),
    ).reset_index()


def tab_arch():
    specs = [(1, False, "1"), (1, True, "1+GAP"), (3, False, "3")]
    rows = []
    for nb, gap, name in specs:
        m = SilhouetteCNN(nb, "relu", use_gap=gap)
        convs = [l for l in m.features if l.__class__.__name__ == "Conv2d"]
        cp = sum(p.numel() for c in convs for p in c.parameters())
        fp = sum(p.numel() for p in m.classifier.parameters())
        shapes, size = [], 28
        for c in convs:
            size //= 2
            shapes.append(f"{c.out_channels}$\\times${size}$\\times${size}")
        if gap:
            shapes.append("GAP(128)")
        rows.append((name, " $\\to$ ".join(shapes), m.flat_dim, cp, fp, count_params(m)))
    body = ("\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrr@{}}\\toprule\n"
            "Blocks & Output after each pool & FC inputs & Conv. & FC & Total \\\\\\midrule\n")
    for name, sh, flat, cp, fp, tot in rows:
        body += f"{name} & {sh} & {flat:,} & {cp:,} & {fp:,} & {tot:,} \\\\\n"
    body += "\\bottomrule\\end{tabular*}\n"
    write_tex("tab_arch", body)


def tab_hparam(best):
    """Report each decision in seed order. Each search can select different values."""
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}\toprule",
             r"Split & Batch size & L2 ($\times 10^{-4}$) & ReLU rate ($\times 10^{-3}$) & Sigmoid rate ($\times 10^{-3}$) \\\midrule"]
    for split in SPLITS:
        selected = [best[partition_key(split, seed)] for seed in SEEDS]
        values = [(h["batch_size"], h["weight_decay"] * 10000,
                   h["lr_by_act"]["relu"] * 1000, h["lr_by_act"]["sigmoid"] * 1000)
                  for h in selected]
        columns = [", ".join(f"{v:g}" for v in column) for column in zip(*values)]
        lines.append(" & ".join([split] + columns) + r" \\")
    lines.append(r"\bottomrule\end{tabular*}")
    write_tex("tab_hparam", "\n".join(lines) + "\n")


def tab_core(core):
    s = summarize(core, ["split", "nb", "activation"])
    body = ("\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrr@{}}\\toprule\n"
            "Split & Network & Test (\\%) & Balanced (\\%) & Validation (\\%) & Epoch & Steps & Sec. \\\\\\midrule\n")
    for i, split in enumerate(SPLITS):
        sub = s[s.split == split]
        best = sub.test_m.max()
        for j, (nb, act) in enumerate(CORE):
            r = sub[(sub.nb == nb) & (sub.activation == act)].iloc[0]
            t = f"\\textbf{{{pm(r.test_m, r.test_s)}}}" if r.test_m == best else pm(r.test_m, r.test_s)
            body += (f"{split if j == 0 else ''} & {nb} / {ACT[act]} & {t} & {pm(r.bal_m, r.bal_s)} & "
                     f"{pm(r.val_m, r.val_s)} & {r.best_ep:.0f} & {r.steps:.0f} & {r.time:.1f} \\\\\n")
        if i < len(SPLITS) - 1:
            body += "\\midrule\n"
    body += "\\bottomrule\\end{tabular*}\n"
    write_tex("tab_core", body)


def ext_lookup(core, ext):
    allruns = pd.concat([core, ext], ignore_index=True)
    s = summarize(allruns, ["split", "nb", "activation", "use_bn", "dropout_p", "use_gap", "augment"])

    def get(split, key):
        nb, act, bn, do, gap, aug = key
        r = s[(s.split == split) & (s.nb == nb) & (s.activation == act) &
              (s.use_bn == bn) & np.isclose(s.dropout_p, do) &
              (s.use_gap == gap) & (s.augment == aug)]
        return r.iloc[0]
    return get


def tab_extensions(get):
    body = ("\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}ll" + "rrr" * len(EXT_SPLITS) + "@{}}\\toprule\n"
            "Network & Change & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{s}}}" for s in EXT_SPLITS) + " \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
            " & & " + " & ".join(["Test (\\%)", "$\\Delta$", "Bal. (\\%)"] * len(EXT_SPLITS)) +
            " \\\\\\midrule\n")
    for gi, (base_name, base_key, variants) in enumerate(EXT_ROWS):
        for vi, (vname, vkey) in enumerate([("baseline", base_key)] + variants):
            cells = []
            for split in EXT_SPLITS:
                r, b = get(split, vkey), get(split, base_key)
                d = (r.test_m - b.test_m) * 100
                delta = "--" if vi == 0 else f"${d:+.2f}$"
                cells += [pm(r.test_m, r.test_s), delta, f"{r.bal_m * 100:.1f}"]
            body += f"{base_name if vi == 0 else ''} & {vname} & " + " & ".join(cells) + " \\\\\n"
        if gi < len(EXT_ROWS) - 1:
            body += "\\midrule\n"
    body += "\\bottomrule\\end{tabular*}\n"
    write_tex("tab_extensions", body)


def fig_dataset(data):
    X, Y, names = load_silhouettes(data)
    picks = ["elephant", "chair", "bonsai", "starfish", "umbrella", "scorpion"]
    fig, axes = plt.subplots(1, 6, figsize=(3.4, 0.75))
    for ax, w in zip(axes, picks):
        c = next(i for i, n in enumerate(names) if n.lower() == w)
        ax.imshow(X[np.flatnonzero(Y == c)[0], 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(names[c], fontsize=7, pad=3)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.08, left=0, right=1, top=0.82, bottom=0)
    save_fig(fig, "fig0_dataset")


def paired_axis(ax, values, names, title, colors):
    """Small marks are paired seed differences, diamonds are their means."""
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color="#666666", lw=0.9)
    for i, (diff, col) in enumerate(zip(values, colors)):
        ax.scatter(diff, i + np.linspace(-0.28, 0.02, len(diff)), s=14,
                   edgecolors=col, facecolors="white", linewidths=0.85, zorder=3)
        ax.scatter(diff.mean(), i + 0.23, color=col, s=20, marker="D", zorder=4)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="both", length=0, pad=4, labelsize=8)
    ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=6)
    ax.set_xlabel("Change in test accuracy (percentage points)", labelpad=4)
    ax.spines["left"].set_visible(False)


def fig_core(core):
    pivot = core.pivot(index=["split", "seed"], columns=["nb", "activation"], values="test_acc")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.94), sharex=True)
    for ax, title, pairs in [
        (axes[0], "Three blocks minus one", [
            ("ReLU", (3, "relu"), (1, "relu")), ("Sigmoid", (3, "sigmoid"), (1, "sigmoid"))]),
        (axes[1], "ReLU minus Sigmoid", [
            ("1 block", (1, "relu"), (1, "sigmoid")), ("3 blocks", (3, "relu"), (3, "sigmoid"))])
    ]:
        values, names = [], []
        for label, a, b in pairs:
            for split in SPLITS:
                p = pivot.loc[split]
                values.append(100 * (p[a] - p[b]).to_numpy())
                names.append(f"{label}   {split.split('/')[0]}%")
        paired_axis(ax, values, names, title, [PALETTE[0]] * 3 + [PALETTE[3]] * 3)
    fig.tight_layout(pad=0.2, w_pad=1.6)
    save_fig(fig, "fig1_core_accuracy")


def curves(hists, cid, metric):
    a = pd.DataFrame({s: pd.Series(hists[f"{cid}_s{s}"][metric]) for s in SEEDS})
    a = a[a.count(axis=1) >= 3]  # plot an epoch only while >=3 of 5 runs are still training
    return a.index.to_numpy() + 1, a.mean(axis=1).to_numpy(), a.std(axis=1).to_numpy()


def fig_curves(hists):
    pairs = [("(a)", [(3, "relu", 2), (3, "sigmoid", 3)]), ("(b)", [(1, "relu", 0), (3, "relu", 2)])]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.8))
    for row, (tag, cfgs) in enumerate(pairs):
        for col, (metric, name) in enumerate([("acc", "accuracy (%)"), ("loss", "cross-entropy loss")]):
            ax = axes[row, col]
            for nb, act, ci in cfgs:
                cid = f"nb{nb}_{act}_80-10-10"
                for split, ls in (("train", "--"), ("val", "-")):
                    e, m, sd = curves(hists, cid, f"{split}_{metric}")
                    sc = 100 if metric == "acc" else 1
                    ax.plot(e, m * sc, ls, color=PALETTE[ci], lw=1.4 if split == "val" else 1.1,
                            label=f"{nb} / {ACT[act]} {split}")
                    lo = np.maximum(m - sd, 1e-4) if metric == "loss" else m - sd
                    ax.fill_between(e, lo * sc, (m + sd) * sc, color=PALETTE[ci], alpha=0.18, lw=0)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(name[0].upper() + name[1:])
            if metric == "loss":
                ax.set_yscale("log")
            if metric == "acc":
                ax.set_ylim(0, 102)
            comparison = "Activation" if row == 0 else "Depth"
            ax.set_title(f"{tag} {comparison} effect on {name.split(' (')[0]}", loc="left", weight="bold")
    handles = [Line2D([], [], lw=2, color=PALETTE[i], label=label) for i, label in
               [(0, "One block, ReLU"), (2, "Three blocks, ReLU"), (3, "Three blocks, Sigmoid")]]
    handles += [Line2D([], [], lw=1.2, color=MUTED, ls=style, label=label)
                for style, label in [("--", "Train"), ("-", "Validation")]]
    fig.legend(handles=handles, loc="upper center", ncol=5, handlelength=1.6,
               handletextpad=0.5, columnspacing=1.35)
    fig.tight_layout(h_pad=1.1, w_pad=1.5, pad=0.25, rect=(0, 0, 1, 0.91))
    save_fig(fig, "fig2_learning_curves")


def fig_extensions(core, ext):
    # Show the marginal benefit of each training change. The GAP architecture
    # comparison is in the table so its larger range does not compress the plot.
    allruns = pd.concat([core, ext], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.0), sharex=True)
    comparisons = [
        ("3S   BN", 3, "sigmoid", "_bn", ""),
        ("3R   BN", 3, "relu", "_bn", ""),
        ("1R   Dropout", 1, "relu", "_do0.5", ""),
        ("3R   Dropout", 3, "relu", "_do0.5", ""),
        ("3R   Dropout after BN", 3, "relu", "_bn_do0.5", "_bn"),
        ("3R   Flips after both", 3, "relu", "_bn_do0.5_hflip", "_bn_do0.5"),
    ]
    for ax, split in zip(axes, EXT_SPLITS):
        p = allruns[allruns.split == split].pivot(index="seed", columns="config_id", values="test_acc")
        values, names = [], []
        for name, nb, act, suffix, base in comparisons:
            prefix = f"nb{nb}_{act}_{split.replace('/', '-')}"
            values.append(100 * (p[prefix + suffix] - p[prefix + base]).to_numpy())
            names.append(name)
        paired_axis(ax, values, names, split, [PALETTE[3], PALETTE[2], PALETTE[0]] + [PALETTE[2]] * 3)
    fig.tight_layout(pad=0.2, w_pad=1.4)
    save_fig(fig, "fig3_extensions")


def print_summary(df, core, ext, hists):
    print("\n=== CORE SUMMARY ===")
    print(summarize(core, ["split", "nb", "activation"]).to_string(index=False))

    print("\n=== PAIRED DIFFERENCES (mean +- std pp, wins/5) ===")
    piv = core.pivot_table(index=["split", "seed"], columns=["nb", "activation"], values="test_acc")
    for split in SPLITS:
        p = piv.loc[split]
        for label, a, b in [
            ("NB3-NB1 (relu)", (3, "relu"), (1, "relu")),
            ("NB3-NB1 (sigmoid)", (3, "sigmoid"), (1, "sigmoid")),
            ("ReLU-Sigmoid (NB=1)", (1, "relu"), (1, "sigmoid")),
            ("ReLU-Sigmoid (NB=3)", (3, "relu"), (3, "sigmoid")),
        ]:
            d = (p[a] - p[b]) * 100
            print(f"{split:8s} | {label:22s}: {d.mean():+6.2f} +- {d.std():.2f} pp ({int((d > 0).sum())}/5)")

    print("\n=== TRAIN-VAL GAPS AT BEST CHECKPOINT (core) ===")
    for cid, grp in core.groupby("config_id"):
        gaps = [(hists[f"{cid}_s{s}"]["train_acc"][ep - 1] - hists[f"{cid}_s{s}"]["val_acc"][ep - 1]) * 100
                for s, ep in zip(grp.seed, grp.best_epoch)]
        tr_acc = [hists[f"{cid}_s{s}"]["train_acc"][ep - 1] * 100 for s, ep in zip(grp.seed, grp.best_epoch)]
        print(f"{cid:22s}: train_acc={np.mean(tr_acc):.1f}%, gap={np.mean(gaps):.1f} pp")

    print("\n=== EXTENSIONS ===")
    get = ext_lookup(core, ext)
    for split in EXT_SPLITS:
        for base_name, base_key, variants in EXT_ROWS:
            b = get(split, base_key)
            for vname, vkey in [("baseline", base_key)] + variants:
                r = get(split, vkey)
                print(f"{split} | {base_name:12s} | {vname:14s}: acc={r.test_m*100:.2f}+-{r.test_s*100:.2f} "
                      f"(delta={(r.test_m-b.test_m)*100:+.2f} pp), bal={r.bal_m*100:.2f}+-{r.bal_s*100:.2f}")

    main_time = df[df.stage.isin(["core", "ext"])].train_time_sec.sum()
    print(f"\nTotal core+ext training time: {main_time:.1f}s ({main_time / 60:.2f} min)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    df, best, hists = verify(args.results, args.data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    core = df[df.stage == "core"].copy()
    ext = df[df.stage == "ext"].copy()

    tab_arch()
    tab_hparam(best)
    tab_core(core)
    get = ext_lookup(core, ext)
    tab_extensions(get)

    fig_dataset(args.data)
    fig_core(core)
    fig_curves(hists)
    fig_extensions(core, ext)
    print_summary(df, core, ext, hists)


if __name__ == "__main__":
    main()
