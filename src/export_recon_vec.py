"""Person 3 -> Person 2 (fusion): export 512-d pooled ResNet-18 features of the pixel error maps.

For each training source, runs that source's recon ResNet-18 (checkpoints/recon_resnet18.pt for
SD 1.4, recon_resnet18_pixel_t50_ProGAN.pt for ProGAN) on every cached error map and saves the
global-average-pooled trunk output (the input of its fc layer) and its fake logit.

Writes features/recon_vec/
  recon_vec_<source>.npy    float32 [N, 512]  pooled features
  recon_logit_<source>.npy  float32 [N]       the recon detector's logit (recon-only baseline)
  index.csv                 path, label, generator, split of each row (same order as the .npy)
  manifest.json             checkpoints, split file + sha256, t, shapes
Rows = features/recon/t{t}/index.csv: every test image + train/val of SD 1.4 and ProGAN.
Join with the CLIP features on `path`.

Usage: python src/export_recon_vec.py [--t 50]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from recon_model import SPLIT_SETS, pixel_classifier, split_paths
from train_recon import ErrorMaps, ckpt_name

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def export(model, dl):
    feats, logits = [], []
    trunk = torch.nn.Sequential(*list(model.children())[:-1])  # everything up to avgpool
    for x, _ in tqdm(dl, mininterval=30):
        with torch.autocast("cuda", dtype=torch.float16):
            f = trunk(x.cuda(non_blocking=True)).flatten(1).float()
        feats.append(f.cpu())
        logits.append(model.fc(f).view(-1).cpu())
    return torch.cat(feats).numpy(), torch.cat(logits).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=50)
    ap.add_argument("--split_set", default="team", choices=list(SPLIT_SETS))
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    paths = split_paths(args.split_set, args.t)
    feat_dir = paths["features"]
    index = pd.read_csv(feat_dir / "index.csv")
    if int((feat_dir / "done.txt").read_text()) < len(index):
        raise SystemExit(f"{feat_dir} is not fully extracted")
    out = ROOT / "features" / paths["checkpoints"].relative_to(ROOT / "checkpoints") / "recon_vec"
    out.mkdir(parents=True, exist_ok=True)
    index.to_csv(out / "index.csv", index=False)

    manifest = dict(split_csv=paths["csv"].relative_to(ROOT).as_posix(),
                    split_csv_sha256=hashlib.sha256(paths["csv"].read_bytes()).hexdigest(),
                    t=args.t, rows=len(index), feature_dim=512, sources={})
    rows = np.arange(len(index))
    for source in paths["sources"].values():
        ckpt = paths["checkpoints"] / f"{ckpt_name('pixel', source, args.t)}.pt"
        state = torch.load(ckpt, map_location="cpu")
        assert state["kind"] == "pixel" and state["source"] == source and state["t"] == args.t, ckpt
        model = pixel_classifier()
        model.load_state_dict(state["model"])
        model.cuda().eval()
        dl = DataLoader(ErrorMaps(feat_dir / "pixel.npy", rows, index.label.values, state["mean"], state["std"]),
                        batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
        vec, logit = export(model, dl)
        if not (np.isfinite(vec).all() and np.isfinite(logit).all()):
            raise RuntimeError(f"non-finite features for {source}")
        np.save(out / f"recon_vec_{source}.npy", vec)
        np.save(out / f"recon_logit_{source}.npy", logit)
        manifest["sources"][source] = dict(checkpoint=ckpt.relative_to(ROOT).as_posix(), shape=list(vec.shape))
        print(f"{source}: {vec.shape} from {ckpt.name}", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
