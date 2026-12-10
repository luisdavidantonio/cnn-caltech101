"""Generates report PDF figures, LaTeX tables, and a summary directly from results/runs.csv."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import RESULTS, SPLITS, SilhouetteCNN, count_params, load_json, load_silhouettes

REPORT = Path(__file__).resolve().parent / "report"
FIGURES = REPORT / "figures"
TABLES = REPORT / "tables"

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CORE = [(1, "relu"), (1, "sigmoid"), (3, "relu"), (3, "sigmoid")]
ACT = {"relu": "ReLU", "sigmoid": "Sigmoid"}
EXT_SPLITS = ["80/10/10", "10/10/80"]
EXT_ROWS = [
    ("NB=3 Sigmoid", (3, "sigmoid", False, 0.0, False, False), [
        ("+BN", (3, "sigmoid", True, 0.0, False, False)),
    ]),
    ("NB=3 ReLU", (3, "relu", False, 0.0, False, False), [
        ("+BN", (3, "relu", True, 0.0, False, False)),
        ("+Dropout", (3, "relu", False, 0.5, False, False)),
        ("+BN+Dropout", (3, "relu", True, 0.5, False, False)),
        ("+BN+DO+HFlip", (3, "relu", True, 0.5, False, True)),
    ]),
    ("NB=1 ReLU", (1, "relu", False, 0.0, False, False), [
        ("+Dropout", (1, "relu", False, 0.5, False, False)),
        ("+GAP", (1, "relu", False, 0.0, True, False)),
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
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_tex(name, body):
    (TABLES / f"{name}.tex").write_text(body)


def load_runs():
    df = pd.read_csv(RESULTS / "runs.csv")
    for col in ("use_bn", "use_gap", "augment"):
        df[col] = df[col].astype(str).str.lower().eq("true")
    df["dropout_p"] = df["dropout_p"].astype(float)
    return df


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
    body = ("\\begin{tabular}{@{}llrrrr@{}}\\toprule\n"
            "NB & Feature maps after pool & Flat & Conv params & FC params & Total \\\\\\midrule\n")
    for name, sh, flat, cp, fp, tot in rows:
        body += f"{name} & {sh} & {flat:,} & {cp:,} & {fp:,} & {tot:,} \\\\\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_arch", body)


def tab_hparam(df, best):
    s_a = df[df.stage == "search_A"].pivot_table(index="lr", columns="batch_size", values="best_val_acc")
    lr_r, lr_s = best["lr_by_act"]["relu"], best["lr_by_act"]["sigmoid"]
    body = ("\\begin{tabular}{@{}l" + "r" * len(s_a.columns) + "@{}}\\toprule\n"
            "ReLU LR $\\backslash$ batch & " + " & ".join(str(c) for c in s_a.columns) + " \\\\\\midrule\n")
    for lr, r in s_a.iterrows():
        cells = [f"\\textbf{{{v * 100:.1f}}}" if (lr == lr_r and bs == best["batch_size"])
                 else f"{v * 100:.1f}" for bs, v in r.items()]
        body += f"{lr:g} & " + " & ".join(cells) + " \\\\\n"
    s_b = df[(df.stage == "search_B") | ((df.stage == "search_A") & (df.lr == lr_r) &
                                        (df.batch_size == best["batch_size"]))].sort_values("weight_decay")
    s_c = df[df.stage == "search_C"].sort_values("lr")
    ncol = len(s_a.columns) + 1
    b_str = ", ".join(f"\\textbf{{{w:g}: {v * 100:.1f}}}" if w == best["weight_decay"]
                      else f"{w:g}: {v * 100:.1f}" for w, v in zip(s_b.weight_decay, s_b.best_val_acc))
    c_str = ", ".join(f"\\textbf{{{l:g}: {v * 100:.1f}}}" if l == lr_s
                      else f"{l:g}: {v * 100:.1f}" for l, v in zip(s_c.lr, s_c.best_val_acc))
    body += f"\\midrule\\multicolumn{{{ncol}}}{{@{{}}p{{0.94\\columnwidth}}}}{{Stage B (ReLU wd): {b_str}}} \\\\\n"
    body += f"\\multicolumn{{{ncol}}}{{@{{}}p{{0.94\\columnwidth}}}}{{Stage C (Sigmoid LR): {c_str}}} \\\\\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_hparam", body)


def tab_core(core):
    s = summarize(core, ["split", "nb", "activation"])
    body = ("\\begin{tabular}{@{}llrrrrrr@{}}\\toprule\n"
            "Split & Config & Test acc (\\%) & Bal. acc (\\%) & Val acc (\\%) & Best ep. & Steps & Time (s) \\\\\\midrule\n")
    for i, split in enumerate(SPLITS):
        sub = s[s.split == split]
        best = sub.test_m.max()
        for j, (nb, act) in enumerate(CORE):
            r = sub[(sub.nb == nb) & (sub.activation == act)].iloc[0]
            t = f"\\textbf{{{pm(r.test_m, r.test_s)}}}" if r.test_m == best else pm(r.test_m, r.test_s)
            body += (f"{split if j == 0 else ''} & NB={nb} {ACT[act]} & {t} & {pm(r.bal_m, r.bal_s)} & "
                     f"{pm(r.val_m, r.val_s)} & {r.best_ep:.0f} & {r.steps:.0f} & {r.time:.1f} \\\\\n")
        if i < len(SPLITS) - 1:
            body += "\\midrule\n"
    body += "\\bottomrule\\end{tabular}\n"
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
    body = ("\\begin{tabular}{@{}ll" + "rrr" * len(EXT_SPLITS) + "@{}}\\toprule\n"
            "Base & Variant & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{s}}}" for s in EXT_SPLITS) + " \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
            " & & " + " & ".join(["Test acc (\\%)", "$\\Delta$", "Bal. (\\%)"] * len(EXT_SPLITS)) +
            " \\\\\\midrule\n")
    for gi, (base_name, base_key, variants) in enumerate(EXT_ROWS):
        for vi, (vname, vkey) in enumerate([("baseline", base_key)] + variants):
            cells = []
            for split in EXT_SPLITS:
                r, b = get(split, vkey), get(split, base_key)
                d = (r.test_m - b.test_m) * 100
                cells += [pm(r.test_m, r.test_s), "--" if vi == 0 else f"${d:+.1f}$", f"{r.bal_m * 100:.1f}"]
            body += f"{base_name if vi == 0 else ''} & {vname} & " + " & ".join(cells) + " \\\\\n"
        if gi < len(EXT_ROWS) - 1:
            body += "\\midrule\n"
    body += "\\bottomrule\\end{tabular}\n"
    write_tex("tab_extensions", body)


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
    save_fig(fig, "fig0_dataset")


def fig_core(core):
    s = summarize(core, ["split", "nb", "activation"])
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    w, gap, x = 0.2, 0.012, np.arange(len(SPLITS))
    for i, (nb, act) in enumerate(CORE):
        sub = s[(s.nb == nb) & (s.activation == act)].set_index("split").loc[list(SPLITS)]
        xs = x + (i - 1.5) * w
        ax.bar(xs, sub.test_m * 100, w - gap, yerr=sub.test_s * 100, color=PALETTE[i],
               label=f"NB={nb} {ACT[act]}", error_kw=dict(lw=0.8, capsize=1.5, ecolor=TEXT))
        for xi, m, sd in zip(xs, sub.test_m * 100, sub.test_s * 100):
            ax.text(xi, m + sd + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=5.2,
                    color=TEXT, rotation=90, rotation_mode="default")
    ax.set_xticks(x, [f"{k}\n(train/val/test)" if i == 0 else k for i, k in enumerate(SPLITS)])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, max(s.test_m * 100 + s.test_s * 100) + 9)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=0.9,
              columnspacing=0.6, handletextpad=0.3, fontsize=6)
    save_fig(fig, "fig1_core_accuracy")


def curves(hists, cid, metric):
    a = pd.DataFrame({s: pd.Series(hists[f"{cid}_s{s}"][metric]) for s in range(5)})
    a = a[a.count(axis=1) >= 3]  # plot an epoch only while >=3 of 5 runs are still training
    return a.index.to_numpy() + 1, a.mean(axis=1).to_numpy(), a.std(axis=1).to_numpy()


def fig_curves(hists):
    pairs = [("(a)", [(3, "relu", 2), (3, "sigmoid", 3)]), ("(b)", [(1, "relu", 0), (3, "relu", 2)])]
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
                            label=f"NB={nb} {ACT[act]} {split}")
                    lo = np.maximum(m - sd, m * 0.2) if metric == "loss" else m - sd
                    ax.fill_between(e, lo * sc, (m + sd) * sc, color=PALETTE[ci], alpha=0.18, lw=0)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(name[0].upper() + name[1:])
            if metric == "loss":
                ax.set_yscale("log")
            ax.set_title(f"{tag} {' vs '.join(f'NB={nb} {ACT[a]}' for nb, a, _ in cfgs)}: "
                         f"{name.split(' (')[0]}", loc="left")
            if col == 0:
                ax.legend(loc="lower right", ncol=1)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    save_fig(fig, "fig2_learning_curves")


def fig_extensions(get):
    colors = {
        "baseline": MUTED, "+BN": PALETTE[0], "+Dropout": PALETTE[1],
        "+BN+Dropout": PALETTE[2], "+BN+DO+HFlip": PALETTE[3], "+GAP": "#7b61ff",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=False)
    for ax, split in zip(axes, EXT_SPLITS):
        xpos, ticks, ticklabels = 0.0, [], []
        for base_name, base_key, variants in EXT_ROWS:
            start = xpos
            for vname, vkey in [("baseline", base_key)] + variants:
                r = get(split, vkey)
                ax.bar(xpos, r.test_m * 100, 0.78, yerr=r.test_s * 100, color=colors[vname],
                       error_kw=dict(lw=0.8, capsize=1.5, ecolor=TEXT))
                ax.text(xpos, r.test_m * 100 + r.test_s * 100 + 0.8, f"{r.test_m * 100:.1f}",
                        ha="center", va="bottom", fontsize=5.2, color=TEXT)
                xpos += 1
            ticks.append((start + xpos - 1) / 2)
            ticklabels.append(base_name)
            xpos += 0.7
        ax.set_xticks(ticks, ticklabels)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Split {split}", loc="left")
        ax.set_ylabel("Test accuracy (%)")
        lo = min(get(split, key).test_m - get(split, key).test_s
                 for _, base_k, v in EXT_ROWS for key in [base_k] + [x[1] for x in v])
        ax.set_ylim(max(0, lo * 100 - 5), None)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, colors.keys(), ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.08),
               columnspacing=0.9, handlelength=1.0, fontsize=6.5)
    fig.tight_layout()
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
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    best = load_json(RESULTS / "best_hparams.json")
    hists = load_json(RESULTS / "histories.json")
    core = df[df.stage == "core"].copy()
    ext = df[df.stage == "ext"].copy()

    tab_arch()
    tab_hparam(df, best)
    tab_core(core)
    get = ext_lookup(core, ext)
    tab_extensions(get)

    fig_dataset()
    fig_core(core)
    fig_curves(hists)
    fig_extensions(get)
    print_summary(df, core, ext, hists)


if __name__ == "__main__":
    main()
