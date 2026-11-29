"""Builds every figure and LaTeX table in results/ directly from the CSV/JSON logs."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.dataset import SPLITS, load_silhouettes
from src.models import SilhouetteCNN
from src.utils import FIGURES, RESULTS, TABLES, count_params, load_json

# Reference categorical palette, slots 1-4 in fixed order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CORE = [(1, "relu"), (1, "sigmoid"), (3, "relu"), (3, "sigmoid")]
ACT = {"relu": "ReLU", "sigmoid": "Sigmoid"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def label(nb, act):
    return f"NB={nb} {ACT[act]}"


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def pm(m, s, scale=100, fmt=".1f"):
    return f"{m * scale:{fmt}} $\\pm$ {s * scale:{fmt}}"


def write_tex(name, body):
    (TABLES / f"{name}.tex").write_text(body)


def load_runs(path):
    df = pd.read_csv(path)
    df["use_bn"] = df["use_bn"].astype(str).str.lower().eq("true")
    return df


# ---------------------------------------------------------------- tables
def tab_arch():
    rows = []
    for nb in (1, 3):
        m = SilhouetteCNN(nb, "relu")
        convs = [l for l in m.features if l.__class__.__name__ == "Conv2d"]
        conv_p = sum(p.numel() for c in convs for p in c.parameters())
        fc_p = sum(p.numel() for p in m.classifier.parameters())
        shapes, size = [], 28
        for c in convs:
            size //= 2
            shapes.append(f"{c.out_channels}$\\times${size}$\\times${size}")
        rows.append((nb, " $\\to$ ".join(shapes), m.flat_dim, conv_p, fc_p, count_params(m)))
    body = ("\\begin{tabular}{@{}clrrrr@{}}\\toprule\n"
            "NB & Feature maps after pool & Flat & Conv params & FC params & Total \\\\\\midrule\n")
    for nb, sh, flat, cp, fp, tot in rows:
        body += f"{nb} & {sh} & {flat:,} & {cp:,} & {fp:,} & {tot:,} \\\\\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_arch", body)


def tab_hparam():
    df = pd.read_csv(RESULTS / "hparam_search.csv")
    best = load_json(RESULTS / "best_hparams.json")
    a = df[df.stage == "A"].pivot_table(index="lr", columns="batch_size", values="best_val_acc")
    body = ("\\begin{tabular}{@{}l" + "r" * len(a.columns) + "@{}}\\toprule\n"
            "LR $\\backslash$ batch & " + " & ".join(str(c) for c in a.columns) +
            " \\\\\\midrule\n")
    for lr, r in a.iterrows():
        cells = []
        for bs, v in r.items():
            s = f"{v * 100:.1f}"
            if lr == best["lr"] and bs == best["batch_size"]:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        body += f"{lr:g} & " + " & ".join(cells) + " \\\\\n"
    b = df[(df.stage == "B") | ((df.stage == "A") & (df.lr == best["lr"]) &
                                (df.batch_size == best["batch_size"]))]
    b = b.sort_values("weight_decay")
    body += "\\midrule\\multicolumn{" + str(len(a.columns) + 1) + "}{@{}p{0.92\\columnwidth}}{Stage B (lr, batch fixed), weight decay: "
    body += ", ".join(
        (f"\\textbf{{{w:g}: {v * 100:.1f}}}" if w == best["weight_decay"] else f"{w:g}: {v * 100:.1f}")
        for w, v in zip(b.weight_decay, b.best_val_acc)) + "} \\\\\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_hparam", body)


def summarize(df, keys):
    g = df.groupby(keys)
    return g.agg(test_m=("test_acc", "mean"), test_s=("test_acc", "std"),
                 val_m=("best_val_acc", "mean"), val_s=("best_val_acc", "std"),
                 best_ep=("best_epoch", "mean"), epochs=("epochs_run", "mean"),
                 time=("train_time_sec", "mean"), n=("seed", "count")).reset_index()


def tab_core(core):
    s = summarize(core, ["split", "nb", "activation"])
    body = ("\\begin{tabular}{@{}llrrrrr@{}}\\toprule\n"
            "Split & Config & Test acc (\\%) & Val acc (\\%) & Best ep. & Epochs & Time (s) \\\\\\midrule\n")
    for i, split in enumerate(SPLITS):
        sub = s[s.split == split]
        best = sub.test_m.max()
        for j, (nb, act) in enumerate(CORE):
            r = sub[(sub.nb == nb) & (sub.activation == act)].iloc[0]
            t = pm(r.test_m, r.test_s)
            if r.test_m == best:
                t = f"\\textbf{{{t}}}"
            body += (f"{split if j == 0 else ''} & {label(nb, act)} & {t} & "
                     f"{pm(r.val_m, r.val_s)} & {r.best_ep:.0f} & {r.epochs:.0f} & {r.time:.0f} \\\\\n")
        if i < len(SPLITS) - 1:
            body += "\\midrule\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_core", body)


def paired_stats(core):
    """Paired t-tests over the 5 shared seeds (same splits) for the two main factors."""
    out = []
    piv = core.pivot_table(index=["split", "seed"], columns=["nb", "activation"], values="test_acc")
    for split in SPLITS:
        p = piv.loc[split]
        comps = [("NB3-NB1", "relu", (3, "relu"), (1, "relu")),
                 ("NB3-NB1", "sigmoid", (3, "sigmoid"), (1, "sigmoid")),
                 ("ReLU-Sigmoid", "NB=1", (1, "relu"), (1, "sigmoid")),
                 ("ReLU-Sigmoid", "NB=3", (3, "relu"), (3, "sigmoid"))]
        for comp, within, a, b in comps:
            d = p[a] - p[b]
            t = stats.ttest_rel(p[a], p[b])
            out.append({"split": split, "comparison": comp, "within": within,
                        "mean_diff_pp": round(d.mean() * 100, 2),
                        "std_diff_pp": round(d.std() * 100, 2),
                        "wins": int((d > 0).sum()), "n": len(d),
                        "t": round(t.statistic, 2), "p": float(f"{t.pvalue:.2g}")})
    pd.DataFrame(out).to_csv(RESULTS / "paired_tests.csv", index=False)
    return pd.DataFrame(out)


EXT_ROWS = [
    ("NB=3 Sigmoid", (3, "sigmoid", False, 0.0), [("+BN", (3, "sigmoid", True, 0.0))]),
    ("NB=3 ReLU", (3, "relu", False, 0.0), [("+BN", (3, "relu", True, 0.0)),
                                            ("+Dropout", (3, "relu", False, 0.5)),
                                            ("+BN+Dropout", (3, "relu", True, 0.5))]),
    ("NB=1 ReLU", (1, "relu", False, 0.0), [("+Dropout", (1, "relu", False, 0.5))]),
]
EXT_SPLITS = ["80/10/10", "10/10/80"]


def ext_lookup(core, ext):
    allruns = pd.concat([core, ext], ignore_index=True)
    allruns["dropout_p"] = allruns["dropout_p"].astype(float)
    s = summarize(allruns, ["split", "nb", "activation", "use_bn", "dropout_p"])

    def get(split, key):
        nb, act, bn, do = key
        r = s[(s.split == split) & (s.nb == nb) & (s.activation == act) &
              (s.use_bn == bn) & np.isclose(s.dropout_p, do)]
        return r.iloc[0]
    return get


def tab_extensions(get):
    body = ("\\begin{tabular}{@{}ll" + "rr" * len(EXT_SPLITS) + "@{}}\\toprule\n"
            "Base & Variant & " + " & ".join(
                f"\\multicolumn{{2}}{{c}}{{{s}}}" for s in EXT_SPLITS) + " \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\n"
            " & & " + " & ".join(["Test acc (\\%)", "$\\Delta$"] * len(EXT_SPLITS)) +
            " \\\\\\midrule\n")
    for gi, (base_name, base_key, variants) in enumerate(EXT_ROWS):
        for vi, (vname, vkey) in enumerate([("baseline", base_key)] + variants):
            cells = []
            for split in EXT_SPLITS:
                r, b = get(split, vkey), get(split, base_key)
                d = (r.test_m - b.test_m) * 100
                cells += [pm(r.test_m, r.test_s), "--" if vi == 0 else f"{d:+.1f}"]
            body += f"{base_name if vi == 0 else ''} & {vname} & " + " & ".join(cells) + " \\\\\n"
        if gi < len(EXT_ROWS) - 1:
            body += "\\midrule\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_extensions", body)


def tab_budget(core):
    ext = load_runs(RESULTS / "sigmoid_budget_runs.csv")
    base = summarize(core[(core.nb == 3) & (core.activation == "sigmoid")], ["split"]).set_index("split")
    long = summarize(ext, ["split"]).set_index("split")
    relu = summarize(core[(core.nb == 3) & (core.activation == "relu")], ["split"]).set_index("split")
    body = ("\\begin{tabular}{@{}lrrrr@{}}\\toprule\n"
            "Split & Budget 100/30 & Budget 150/100 & Best ep. & NB=3 ReLU \\\\\\midrule\n")
    for split in SPLITS:
        b, l, r = base.loc[split], long.loc[split], relu.loc[split]
        body += (f"{split} & {pm(b.test_m, b.test_s)} & {pm(l.test_m, l.test_s)} & "
                 f"{l.best_ep:.0f} & {pm(r.test_m, r.test_s)} \\\\\n")
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_budget", body)


LAB_VARIANTS = [("01", "default", "baseline"), ("m1", "default", "inputs $[-1,1]$"),
                ("01", "glorot", "Glorot init"), ("m1", "glorot", "both (MATLAB-like)"),
                ("zprov", "default", "provided z-score"),
                ("ztrain", "default", "z-score (train only)")]


def plateau_epoch(hists, cid, seed, thresh=0.15):
    """First epoch with val acc above 15% (majority-class rate is 9.2%)."""
    v = hists[f"{cid}_s{seed}"]["val_acc"]
    return next((i + 1 for i, x in enumerate(v) if x > thresh), np.nan)


def tab_lab_defaults(core):
    abl = pd.read_csv(RESULTS / "input_init_runs.csv")
    base = core[core.nb == 3].assign(input_scale="01", init="default")
    d = pd.concat([base, abl], ignore_index=True)
    d = d[d.split.isin(EXT_SPLITS)].copy()
    hists = load_json(RESULTS / "core_histories.json") | load_json(RESULTS / "input_init_histories.json")
    d["plateau"] = [plateau_epoch(hists, c, s) for c, s in zip(d.config_id, d.seed)]
    piv = d.pivot_table(index=["split", "activation", "seed"],
                        columns=["input_scale", "init"], values="test_acc")
    tests = []
    for (split, act), p in piv.groupby(level=[0, 1]):
        b = p[("01", "default")]
        for sc, ini, _ in LAB_VARIANTS[1:]:
            t = stats.ttest_rel(p[(sc, ini)], b)
            tests.append({"split": split, "activation": act, "variant": f"{sc}_{ini}",
                          "mean_diff_pp": round((p[(sc, ini)] - b).mean() * 100, 2),
                          "wins": int(((p[(sc, ini)] - b) > 0).sum()),
                          "p": float(f"{t.pvalue:.2g}")})
    for split in EXT_SPLITS:
        for sc, ini, _ in LAB_VARIANTS:
            r, s_ = piv.loc[(split, "relu")][(sc, ini)], piv.loc[(split, "sigmoid")][(sc, ini)]
            t = stats.ttest_rel(r, s_)
            tests.append({"split": split, "activation": "relu-sigmoid", "variant": f"{sc}_{ini}",
                          "mean_diff_pp": round((r - s_).mean() * 100, 2),
                          "wins": int(((r - s_) > 0).sum()), "p": float(f"{t.pvalue:.2g}")})
    pd.DataFrame(tests).to_csv(RESULTS / "input_init_tests.csv", index=False)

    g = d.groupby(["split", "activation", "input_scale", "init"]).agg(
        m=("test_acc", "mean"), s=("test_acc", "std"), pl=("plateau", "mean"))
    body = ("\\begin{tabular}{@{}ll" + "rrr" * len(EXT_SPLITS) + "@{}}\\toprule\n"
            "NB=3 & Variant & " + " & ".join(
                f"\\multicolumn{{3}}{{c}}{{{s}}}" for s in EXT_SPLITS) + " \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
            " & & " + " & ".join(["Test acc (\\%)", "$\\Delta$", "Plat."] * len(EXT_SPLITS)) +
            " \\\\\\midrule\n")
    for ai, act in enumerate(("relu", "sigmoid")):
        for vi, (sc, ini, name) in enumerate(LAB_VARIANTS):
            cells = []
            for split in EXT_SPLITS:
                r, b = g.loc[(split, act, sc, ini)], g.loc[(split, act, "01", "default")]
                cells += [pm(r.m, r.s), "--" if vi == 0 else f"{(r.m - b.m) * 100:+.1f}",
                          f"{r.pl:.1f}"]
            body += f"{ACT[act] if vi == 0 else ''} & {name} & " + " & ".join(cells) + " \\\\\n"
        if ai == 0:
            body += "\\midrule\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_lab_defaults", body)


# ---------------------------------------------------------------- figures
def fig_core(core):
    s = summarize(core, ["split", "nb", "activation"])
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    w, gap = 0.2, 0.012
    x = np.arange(len(SPLITS))
    for i, (nb, act) in enumerate(CORE):
        sub = s[(s.nb == nb) & (s.activation == act)].set_index("split").loc[list(SPLITS)]
        xs = x + (i - 1.5) * w
        ax.bar(xs, sub.test_m * 100, w - gap, yerr=sub.test_s * 100, color=PALETTE[i],
               label=label(nb, act), error_kw=dict(lw=0.8, capsize=1.5, ecolor=TEXT))
        for xi, m, sd in zip(xs, sub.test_m * 100, sub.test_s * 100):
            ax.text(xi, m + sd + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=5.2,
                    color=TEXT, rotation=90, rotation_mode="default")
    ax.set_xticks(x, [f"{k}\n(train/val/test)" if i == 0 else k for i, k in enumerate(SPLITS)])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, max(s.test_m * 100 + s.test_s * 100) + 9)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=0.9,
              columnspacing=0.6, handletextpad=0.3, fontsize=6)
    save(fig, "fig1_core_accuracy")


def curves(hists, cid, metric):
    runs = [hists[f"{cid}_s{s}"][metric] for s in range(5)]
    L = max(len(r) for r in runs)
    a = np.full((len(runs), L), np.nan)
    for i, r in enumerate(runs):
        a[i, :len(r)] = r
    count = (~np.isnan(a)).sum(0)
    keep = count >= 3
    return np.arange(1, L + 1)[keep], np.nanmean(a, 0)[keep], np.nanstd(a, 0)[keep]


def fig_curves(hists):
    pairs = [("(a)", [(3, "relu", 2), (3, "sigmoid", 3)]),
             ("(b)", [(1, "relu", 0), (3, "relu", 2)])]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.0))
    for row, (tag, cfgs) in enumerate(pairs):
        for col, (metric, name) in enumerate([("acc", "accuracy (%)"), ("loss", "cross-entropy loss")]):
            ax = axes[row, col]
            for nb, act, ci in cfgs:
                cid = f"nb{nb}_{act}_80-10-10"
                for split, ls in (("train", "--"), ("val", "-")):
                    e, m, sd = curves(hists, cid, f"{split}_{metric}")
                    sc = 100 if metric == "acc" else 1
                    ax.plot(e, m * sc, ls, color=PALETTE[ci], lw=1.4 if split == "val" else 1.1,
                            label=f"{label(nb, act)} {split}")
                    lo = np.maximum(m - sd, m * 0.2) if metric == "loss" else m - sd
                    ax.fill_between(e, lo * sc, (m + sd) * sc, color=PALETTE[ci],
                                    alpha=0.18, lw=0)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(name[0].upper() + name[1:])
            if metric == "loss":
                ax.set_yscale("log")
            ax.set_title(f"{tag} {' vs '.join(label(nb, a) for nb, a, _ in cfgs)}: "
                         f"{name.split(' (')[0]}", loc="left")
            if col == 0:
                ax.legend(loc="lower right", ncol=1)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    save(fig, "fig2_learning_curves")


def fig_extensions(get):
    variant_color = {"baseline": MUTED, "+BN": PALETTE[0], "+Dropout": PALETTE[1],
                     "+BN+Dropout": PALETTE[2]}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=False)
    for ax, split in zip(axes, EXT_SPLITS):
        xpos, ticks, ticklabels = 0.0, [], []
        for base_name, base_key, variants in EXT_ROWS:
            start = xpos
            for vname, vkey in [("baseline", base_key)] + variants:
                r = get(split, vkey)
                ax.bar(xpos, r.test_m * 100, 0.78, yerr=r.test_s * 100,
                       color=variant_color[vname], error_kw=dict(lw=0.8, capsize=1.5, ecolor=TEXT))
                ax.text(xpos, r.test_m * 100 + r.test_s * 100 + 0.8, f"{r.test_m * 100:.1f}",
                        ha="center", va="bottom", fontsize=5.5, color=TEXT)
                xpos += 1
            ticks.append((start + xpos - 1) / 2)
            ticklabels.append(base_name)
            xpos += 0.7
        ax.set_xticks(ticks, ticklabels)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Split {split}", loc="left")
        ax.set_ylabel("Test accuracy (%)")
        lo = min(get(split, k).test_m - get(split, k).test_s
                 for _, k, v in EXT_ROWS for k in [k] + [x[1] for x in v])
        ax.set_ylim(max(0, lo * 100 - 5), None)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in variant_color.values()]
    fig.legend(handles, variant_color.keys(), ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig3_extensions")


def fig_dataset():
    X, Y, names = load_silhouettes()
    picks = ["elephant", "chair", "bonsai", "starfish", "umbrella", "scorpion"]
    fig, axes = plt.subplots(1, 6, figsize=(3.4, 0.75))
    for ax, w in zip(axes, picks):
        c = next(i for i, n in enumerate(names) if n.lower() == w)
        ax.imshow(X[np.flatnonzero(Y == c)[0], 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(names[c], fontsize=6, pad=2)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.08, left=0, right=1, top=0.82, bottom=0)
    save(fig, "fig0_dataset")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    tab_arch()
    fig_dataset()
    if (RESULTS / "hparam_search.csv").exists():
        tab_hparam()
    if (RESULTS / "core_runs.csv").exists():
        core = load_runs(RESULTS / "core_runs.csv")
        tab_core(core)
        print(paired_stats(core).to_string())
        fig_core(core)
        fig_curves(load_json(RESULTS / "core_histories.json"))
        if (RESULTS / "sigmoid_budget_runs.csv").exists():
            tab_budget(core)
        if (RESULTS / "input_init_runs.csv").exists():
            tab_lab_defaults(core)
        if (RESULTS / "extension_runs.csv").exists():
            get = ext_lookup(core, load_runs(RESULTS / "extension_runs.csv"))
            tab_extensions(get)
            fig_extensions(get)
    sync_report()


def sync_report():
    """Copy the PDF figures and .tex tables next to report/main.tex (self-contained for upload)."""
    report = RESULTS.parent / "report"
    for sub, pattern in (("figures", "fig*.pdf"), ("tables", "tab_*.tex")):
        dst = report / sub
        dst.mkdir(exist_ok=True)
        for f in (RESULTS / sub).glob(pattern):
            shutil.copy2(f, dst / f.name)


if __name__ == "__main__":
    main()
