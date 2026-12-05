"""Figures for protocols (ii) and (iii) from results/robustness.csv and results/adversarial.csv.

  results/robustness.png            AUC (top) and accuracy (bottom) vs severity, one panel per
                                    perturbation; mean over the 9 generators of the eval subset
  results/adversarial_whitebox.png  accuracy vs eps when each model is attacked white-box
  results/adversarial_transfer.png  accuracy of each target (columns) on images crafted on each
                                    model (rows), for one attack/eps (default PGD, 8/255)

Encoding: colour = detector family (A CNN, B CLIP, C recon, D fusion), marker = model within the
family, line style = training source (solid SD 1.4, dashed ProGAN). The CSVs are the table view.
Usage: python src/plot_evaluations.py [--attack pgd --eps 8]
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FAMILY = {"cnn": ("A", "#2a78d6"), "clip_linear": ("B", "#eb6834"), "clip_knn": ("B", "#eb6834"),
          "recon": ("C", "#1baf7a"), "fusion": ("D", "#eda100")}
MARKERS = ["o", "s", "^", "D"]
SEVERITY_ORDER = {"jpeg": [100, 90, 70, 50], "downscale": [256, 128], "blur": [0, 1, 2]}
SEVERITY_LABEL = {"jpeg": "JPEG quality", "downscale": "downscale to (px)", "blur": "Gaussian blur sigma"}
CLEAN_AS = {"jpeg": 100, "downscale": 256, "blur": 0}

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8a85", "legend.frameon": False})


def styles(detectors):
    """detector -> plot kwargs; colour by family, marker by model within family, dash by source."""
    from detectors import registry
    reg = registry()
    seen, out = {}, {}
    for d in detectors:
        spec = reg.get(d, {"kind": "cnn", "model": d, "source": ""})
        fam, color = FAMILY.get(spec["kind"], ("?", "#6b6b66"))
        models = seen.setdefault(fam, [])
        if spec.get("model", d) not in models:
            models.append(spec.get("model", d))
        marker = MARKERS[models.index(spec.get("model", d)) % len(MARKERS)]
        dashed = "progan" in str(spec.get("source", "")).lower()
        out[d] = dict(color=color, marker=marker, ls="--" if dashed else "-", lw=1.6, ms=5,
                      mec="white", mew=0.8, label=f"({fam}) {d}")
    return out


def robustness(path, out):
    df = pd.read_csv(path)
    mean = df.groupby(["detector", "perturbation", "severity"])[["AUC", "accuracy"]].mean().reset_index()
    clean = mean[mean.perturbation == "clean"]
    st = styles(sorted(mean.detector.unique()))
    perts = [p for p in SEVERITY_ORDER if p in set(mean.perturbation)]
    fig, axes = plt.subplots(2, len(perts), figsize=(2.4 * len(perts) + 1.6, 4.2), squeeze=False, sharey="row")
    for j, p in enumerate(perts):
        order = SEVERITY_ORDER[p]
        for d, s in st.items():
            pts = pd.concat([clean[clean.detector == d].assign(severity=CLEAN_AS[p]),
                             mean[(mean.detector == d) & (mean.perturbation == p)]])
            pts = pts.set_index("severity").reindex(order).dropna()
            xs = [order.index(v) for v in pts.index]
            for i, metric in enumerate(["AUC", "accuracy"]):
                axes[i, j].plot(xs, pts[metric].values, **s)
        for i, metric in enumerate(["AUC", "accuracy"]):
            ax = axes[i, j]
            ax.set_xticks(range(len(order)), ["clean" if v == CLEAN_AS[p] else f"{v:g}" for v in order])
            ax.axhline(0.5, color="#8a8a85", lw=0.8, ls=":")
            if j == 0:
                ax.set_ylabel(f"mean {metric}")
        axes[0, j].set_title(SEVERITY_LABEL[p])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


def whitebox(path, out):
    df = pd.read_csv(path)
    clean = df[df.attack == "none"].groupby("detector").accuracy.mean()
    wb = df[df.crafted_on == df.detector].groupby(["detector", "attack", "eps"]).accuracy.mean().reset_index()
    if wb.empty:
        return
    st = styles(sorted(wb.detector.unique()))
    attacks = sorted(wb.attack.unique())
    fig, axes = plt.subplots(1, len(attacks), figsize=(2.8 * len(attacks) + 1.6, 2.4), squeeze=False, sharey=True)
    for j, a in enumerate(attacks):
        ax = axes[0, j]
        for d, s in st.items():
            pts = wb[(wb.detector == d) & (wb.attack == a)].sort_values("eps")
            xs = [0] + list(pts.eps)
            ys = [clean.get(d, float("nan"))] + list(pts.accuracy)
            ax.plot(xs, ys, **s)
        ax.set_title(f"white-box {a.upper()}")
        ax.set_xlabel("eps (/255)")
        ax.axhline(0.5, color="#8a8a85", lw=0.8, ls=":")
    axes[0, 0].set_ylabel("mean accuracy")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


def transfer(path, out, attack, eps):
    df = pd.read_csv(path)
    sel = df[((df.attack == attack) & (df.eps == eps)) | (df.attack == "none")]
    m = sel.groupby(["crafted_on", "detector"]).accuracy.mean().unstack()
    if len(m) < 2:
        return
    rows = ["none"] + [r for r in m.index if r != "none"]
    m = m.loc[rows]
    fig, ax = plt.subplots(figsize=(0.55 * m.shape[1] + 2.2, 0.4 * m.shape[0] + 1.4))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.6 else "#2b2b28")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=45, ha="right")
    ax.set_yticks(range(m.shape[0]), ["clean" if r == "none" else r for r in m.index])
    ax.set_xlabel("target detector")
    ax.set_ylabel("adversarial images crafted on")
    ax.set_title(f"Transfer: {attack.upper()}, eps {eps:g}/255 (row = column: white-box)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, label="mean accuracy")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robustness", type=Path, default=ROOT / "results" / "robustness.csv")
    ap.add_argument("--adversarial", type=Path, default=ROOT / "results" / "adversarial.csv")
    ap.add_argument("--attack", default="pgd")
    ap.add_argument("--eps", type=float, default=8)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    if args.robustness.exists():
        robustness(args.robustness, args.out_dir / "robustness.png")
    if args.adversarial.exists():
        whitebox(args.adversarial, args.out_dir / "adversarial_whitebox.png")
        transfer(args.adversarial, args.out_dir / "adversarial_transfer.png", args.attack, args.eps)


if __name__ == "__main__":
    main()
