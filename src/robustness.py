"""Protocol (ii): post-processing robustness of any team detector (no retraining).

Each test image of the balanced evaluation subset is degraded, then scored by every detector:
  clean      severity 0
  jpeg       quality 90, 70, 50           (re-encode with PIL)
  downscale  128 (to 128x128 and back to 256, bicubic)
  blur       sigma 1, 2                   (PIL GaussianBlur)
Writes/updates results/robustness.csv:
  detector, model, source, perturbation, severity, generator, n, accuracy, AP, AUC
Rows are upserted, so people can run their own detectors separately.

Usage: python src/robustness.py --models resnet50_sd14 clip_linear_sd14 recon_sd14 ...
       python src/robustness.py --models all            (every registry entry with its files)
Runtime: recon/fusion models run SD 1.5 on every degraded image (~20 img/s); with the default
--per_class 250 (4,500 images x 7 conditions) that is ~30 min, shared by all recon models.
"""
import argparse
import io
import time
from pathlib import Path

import torch
from PIL import Image, ImageFilter

from detectors import available, load_detectors
from eval_common import eval_subset, loader, metric_rows, predict, upsert_csv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "robustness.csv"


class Jpeg:  # classes, not closures: DataLoader workers must pickle them on Windows
    def __init__(self, quality):
        self.quality = quality

    def __call__(self, img):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class Downscale:
    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        return img.resize((self.size, self.size), Image.BICUBIC).resize(img.size, Image.BICUBIC)


class Blur:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(self.sigma))


PERTURBATIONS = {  # name -> {severity: PIL -> PIL}
    "clean": {0: None},
    "jpeg": {q: Jpeg(q) for q in (90, 70, 50)},
    "downscale": {s: Downscale(s) for s in (128,)},
    "blur": {s: Blur(s) for s in (1, 2)},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="registry names, or 'all'")
    ap.add_argument("--perturbations", nargs="+", default=list(PERTURBATIONS), choices=list(PERTURBATIONS))
    ap.add_argument("--per_class", type=int, default=250, help="images per generator and label")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    names = available() if args.models == ["all"] else args.models
    missing = set(names) - set(available(names))
    if missing:
        raise SystemExit(f"files missing for {sorted(missing)} (see configs/detectors.json)")
    dets = load_detectors(names)
    rows = eval_subset(args.per_class)
    print(f"{len(dets)} detectors, {len(rows)} images", flush=True)

    for pert in args.perturbations:
        for sev, fn in PERTURBATIONS[pert].items():
            t0 = time.time()
            probs = {n: [] for n in dets}
            for x, _, _ in loader(rows, fn, args.batch_size, args.workers):
                for n, p in predict(dets, x.cuda(non_blocking=True)).items():
                    probs[n].append(p)
            probs = {n: torch.cat(v).numpy() for n, v in probs.items()}
            res = metric_rows(dets, probs, rows, perturbation=pert, severity=float(sev))
            upsert_csv(res, args.out, ["detector", "perturbation", "severity", "generator"])
            mean = res.groupby("detector")[["accuracy", "AUC"]].mean()
            print(f"{pert} {sev}: {time.time() - t0:.0f}s  "
                  + "  ".join(f"{n} acc {r.accuracy:.3f} AUC {r.AUC:.3f}" for n, r in mean.iterrows()),
                  flush=True)
    print("saved", args.out)


if __name__ == "__main__":
    main()
