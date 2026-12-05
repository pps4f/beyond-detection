"""Protocol (iv): Grad-CAM maps for the CNN detectors (A) and the reconstruction detectors (C).

  cnn   : Grad-CAM on the last conv stage (ResNet-50 layer4, EfficientNet-B0 conv_head); the
          224 centre-crop map is placed back into the 256x256 image.
  recon : Grad-CAM on layer4 of the ResNet-18 that classifies the error map; the error map is
          computed without gradients, so no back-propagation through SD 1.5.
The explained class is the predicted one (fake logit if logit > 0, else real = -logit).

Writes results/gradcam.png: one row per image (one fake per generator, then reals), columns =
image | for each model: CAM overlay (+ error map for recon models). Also results/gradcam/
<detector>_mean.npy: mean CAM per generator over --n_mean fakes (where the model looks on average).

Usage: python src/gradcam.py --models resnet50_sd14 recon_sd14 [--reals 2] [--n_mean 100]
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from detectors import load_detectors
from eval_common import GENERATOR_ORDER, ImageRows, eval_subset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHORT = {"stable_diffusion_v_1_4": "SD 1.4", "stable_diffusion_v_1_5": "SD 1.5", "wukong": "Wukong",
         "Midjourney": "Midjourney", "ADM": "ADM", "glide": "GLIDE", "VQDM": "VQDM",
         "ProGAN": "ProGAN", "BigGAN": "BigGAN"}


def gradcam(det, x):
    """x: [B,3,256,256] 0-1 -> (cam [B,256,256] in 0-1, logit [B], error map or None)."""
    acts = {}
    if det.kind == "cnn":
        layer, inp, err = det.target_layer, x, None
        run = det
    elif det.kind == "recon":
        with torch.no_grad():
            inp = det.error_map(x)
        err = inp.abs().mean(1)
        layer, run = det.rd.classifier.layer4, det.rd.classifier
    else:
        raise ValueError(f"Grad-CAM is implemented for cnn and recon detectors, not {det.kind}")

    def hook(_, __, out):
        acts["a"] = out
        out.register_hook(lambda g: acts.__setitem__("g", g))

    h = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            inp = inp.detach().requires_grad_(True)  # parameters are frozen; this builds the graph
            logit = run(inp).float().view(-1)
            torch.where(logit > 0, logit, -logit).sum().backward()
    finally:
        h.remove()
    a, g = acts["a"].float(), acts["g"].float()
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    if det.kind == "cnn":  # map of the 224 centre crop -> 256 canvas
        cam = F.pad(F.interpolate(cam, size=224, mode="bilinear", align_corners=False), (16, 16, 16, 16))
    else:
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[:, 0]
    cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8).view(-1, 1, 1)
    return cam.detach().cpu(), logit.detach().cpu(), None if err is None else err.cpu()


def pick_rows(n_reals):
    sub = eval_subset(50)
    fakes = [sub[(sub.generator == g) & (sub.label == 1)].iloc[0] for g in GENERATOR_ORDER]
    reals = [sub[(sub.generator == g) & (sub.label == 0)].iloc[0]
             for g in ["stable_diffusion_v_1_4", "ProGAN", "BigGAN", "ADM"][:n_reals]]
    return fakes + reals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--reals", type=int, default=2, help="real images to add (ImageNet, LSUN, ...)")
    ap.add_argument("--n_mean", type=int, default=100, help="fakes per generator for the mean CAM (0: skip)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "gradcam.png")
    args = ap.parse_args()
    dets = load_detectors(args.models)

    picks = pick_rows(args.reals)
    rows = pd.DataFrame(picks)
    x = torch.stack([ImageRows(rows)[i][0] for i in range(len(rows))]).cuda()
    maps = {n: gradcam(d, x) for n, d in dets.items()}

    cols = 1 + sum(2 if d.kind == "recon" else 1 for d in dets.values())
    fig, axes = plt.subplots(len(rows), cols, figsize=(1.6 * cols, 1.6 * len(rows)), squeeze=False)
    img = x.permute(0, 2, 3, 1).cpu().numpy()
    for i, r in enumerate(rows.itertuples()):
        label = (f"{SHORT.get(r.generator, r.generator)}\nfake" if r.label
                 else f"real\n({'LSUN' if r.generator == 'ProGAN' else 'ImageNet'})")
        axes[i, 0].imshow(img[i])
        axes[i, 0].set_ylabel(label, fontsize=8)
        c = 1
        for n, d in dets.items():
            cam, logit, err = maps[n]
            p = torch.sigmoid(logit[i]).item()
            if err is not None:
                e = err[i].numpy()
                axes[i, c].imshow(e, cmap="magma", vmin=0, vmax=np.percentile(e, 99))
                if i == 0:
                    axes[i, c].set_title(f"{n}\nerror map", fontsize=7)
                c += 1
            axes[i, c].imshow(img[i])
            axes[i, c].imshow(cam[i].numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[i, c].text(4, 20, f"p={p:.2f}", color="white", fontsize=7,
                            bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))
            if i == 0:
                axes[i, c].set_title(f"{n}\nGrad-CAM", fontsize=7)
            c += 1
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    axes[0, 0].set_title("image", fontsize=7)
    fig.tight_layout(pad=0.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)

    if args.n_mean:
        sub = eval_subset(args.n_mean)
        sub = sub[sub.label == 1]
        mean_dir = args.out.parent / "gradcam"
        mean_dir.mkdir(exist_ok=True)
        for n, d in dets.items():
            means = {}
            for g in GENERATOR_ORDER:
                rows_g = sub[sub.generator == g]
                ds = ImageRows(rows_g)
                acc = []
                for s in range(0, len(ds), 16):
                    xb = torch.stack([ds[i][0] for i in range(s, min(s + 16, len(ds)))]).cuda()
                    acc.append(gradcam(d, xb)[0])
                means[g] = torch.cat(acc).mean(0).numpy()
            np.save(mean_dir / f"{n}_mean.npy", np.stack([means[g] for g in GENERATOR_ORDER]))
            print("saved", mean_dir / f"{n}_mean.npy", "(rows:", ", ".join(GENERATOR_ORDER) + ")")


if __name__ == "__main__":
    main()
