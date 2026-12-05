"""Shared pieces of the evaluation protocols (robustness, attacks, Grad-CAM).

eval_subset: a fixed, class-balanced sample of the team test split (same images for every
model and every protocol). Per generator and label the rows are ranked by a hash of the path, so
a smaller --per_class is always a subset of a larger one. Balanced sets also sidestep the BigGAN
imbalance of the full test split (94% fake).
"""
import hashlib
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parent.parent
TEAM_SPLITS = ROOT / "data" / "splits2.csv"
GENERATOR_ORDER = ["stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "wukong", "Midjourney", "ADM",
                   "glide", "VQDM", "ProGAN", "BigGAN"]


def eval_subset(per_class, splits=TEAM_SPLITS, seed=0):
    df = pd.read_csv(splits)
    df = df[df.split == "test"].copy()
    df["_k"] = [hashlib.sha1(f"{seed}:{p}".encode()).hexdigest() for p in df.path]
    df = df.sort_values("_k").groupby(["generator", "label"], sort=False).head(per_class)
    return df.drop(columns="_k").sort_values(["generator", "label", "path"]).reset_index(drop=True)


class ImageRows(Dataset):
    """0-1 image tensors of the given rows, optionally perturbed (PIL -> PIL) first."""

    def __init__(self, rows, perturb=None):
        self.paths, self.labels = list(rows.path), rows.label.values
        self.perturb = perturb

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(ROOT / self.paths[i]).convert("RGB")
        if self.perturb is not None:
            img = self.perturb(img)
        return to_tensor(img), torch.tensor(float(self.labels[i])), i


def loader(rows, perturb=None, batch_size=32, workers=4):
    return DataLoader(ImageRows(rows, perturb), batch_size=batch_size, shuffle=False,
                      num_workers=workers, pin_memory=True)


@torch.no_grad()
def predict(detectors, x):
    """name -> fake probabilities (cpu) for one batch; shared backbones run once (Memo)."""
    return {n: torch.sigmoid(d(x).float()).cpu() for n, d in detectors.items()}


def metric_rows(detectors, probs, rows, **extra):
    """Team metrics per generator (evaluate.evaluate_predictions) + extra key columns."""
    from evaluate import evaluate_predictions
    out = []
    for n, p in probs.items():
        d = detectors[n]
        res = evaluate_predictions(rows.label.values, p, rows.generator.values, d.model, d.source)
        out.append(res.assign(detector=n, **extra))
    out = pd.concat(out, ignore_index=True)
    first = list(extra) + ["detector"]
    return out[first + [c for c in out.columns if c not in first]]


def upsert_csv(new, path, keys):
    """Replace rows with the same keys, keep the rest (so runs can be split across people)."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
        new = new[~new[keys].astype(str).duplicated(keep="last")]  # numeric keys are written as floats
    path.parent.mkdir(parents=True, exist_ok=True)
    new.sort_values(keys).to_csv(path, index=False)
    return new
