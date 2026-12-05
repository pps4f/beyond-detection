"""Person 3: train detectors on cached reconstruction error maps (from extract_recon.py).

  --kind pixel : ResNet-18 from scratch on 3x256x256 pixel error maps
  --kind latent: tiny 4-layer CNN on 4x32x32 latent error maps
Optimiser as Step 2: AdamW lr 1e-4, wd 1e-4, batch 64, 10 epochs, fp16 autocast, BCEWithLogits,
keep the best val AP. Augmentation: horizontal flip only. Maps are normalised per channel
with train-set mean/std (stored in the checkpoint, so ReconDetector can reuse them).

Usage: python src/train_recon.py --kind pixel --source sd14 [--t 50]
Writes checkpoints/recon_resnet18.pt (pixel, SD 1.4, t=50; other runs are named
         <model>_<source>.pt), results/scores/<model>_<source>.csv,
       and upserts results/recon_crossgen.csv (model = recon_resnet18_pixel_t50 etc.)
Uses the team split, data/splits.csv.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from recon_model import SPLIT_SETS, latent_classifier, pixel_classifier, split_paths

ROOT = Path(__file__).resolve().parent.parent
ARCH = {"pixel": "resnet18", "latent": "cnn4"}


class ErrorMaps(Dataset):
    def __init__(self, path, rows, labels, mean, std, flip=False):
        self.path, self.rows, self.labels = path, rows, labels
        self.mean, self.std, self.flip = mean, std, flip
        self.mm = None  # opened lazily in each worker

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        x = torch.from_numpy(np.asarray(self.mm[self.rows[i]], dtype=np.float32))
        x = (x - self.mean) / self.std
        if self.flip and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return x, torch.tensor(self.labels[i], dtype=torch.float32)


def channel_stats(path, rows, n=2000, seed=0):
    mm = np.load(path, mmap_mode="r")
    pick = np.sort(np.random.default_rng(seed).choice(rows, min(n, len(rows)), replace=False))
    x = torch.from_numpy(np.asarray(mm[pick], dtype=np.float32))
    return x.mean((0, 2, 3)).view(-1, 1, 1), x.std((0, 2, 3)).view(-1, 1, 1)


@torch.no_grad()
def predict(model, dl):
    model.eval()
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.sigmoid(model(x.cuda(non_blocking=True)).float().view(-1)).cpu())
    return torch.cat(out).numpy()


def ckpt_name(kind, source, t):
    if kind == "pixel" and source in ("sd14", "stable_diffusion_v_1_4") and t == 50:
        return "recon_resnet18"  # the file name the team plan expects
    return f"{model_name(kind, t)}_{source}"


def model_name(kind, t):
    """`model` column of results/recon_crossgen.csv; the source is its own column."""
    return f"recon_{ARCH[kind]}_{kind}_t{t}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="pixel", choices=["pixel", "latent"])
    ap.add_argument("--source", default="sd14", choices=["sd14", "progan"])
    ap.add_argument("--split_set", default="team", choices=list(SPLIT_SETS))
    ap.add_argument("--t", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="use only this many train/val rows (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    paths = split_paths(args.split_set, args.t)
    source = paths["sources"][args.source]  # the generator name used in that split file
    feat_dir = paths["features"]
    path = feat_dir / f"{args.kind}.npy"
    index = pd.read_csv(feat_dir / "index.csv")
    n_done = int((feat_dir / "done.txt").read_text())
    if n_done < len(index):
        raise SystemExit(f"{feat_dir}: only {n_done}/{len(index)} rows extracted, finish extract_recon.py")

    def rows(split, generator=None):
        m = index.split == split
        if generator is not None:
            m &= index.generator == generator
        r = np.flatnonzero(m.values)
        if args.limit and split != "test":
            r = np.random.default_rng(0).choice(r, min(args.limit, len(r)), replace=False)
        return r

    tr, va, te = rows("train", source), rows("val", source), rows("test")
    labels = index.label.values
    mean, std = channel_stats(path, tr)

    def loader(r, shuffle):
        return DataLoader(ErrorMaps(path, r, labels[r], mean, std, flip=shuffle),
                          batch_size=args.batch_size, shuffle=shuffle, drop_last=shuffle,
                          num_workers=args.workers, pin_memory=True, persistent_workers=True)

    train_dl, val_dl = loader(tr, True), loader(va, False)
    model = (pixel_classifier() if args.kind == "pixel" else latent_classifier()).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler()
    loss_fn = nn.BCEWithLogitsLoss()

    name = model_name(args.kind, args.t)
    paths["checkpoints"].mkdir(parents=True, exist_ok=True)
    ckpt = paths["checkpoints"] / f"{ckpt_name(args.kind, source, args.t)}.pt"
    best_ap = -1
    for epoch in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in train_dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x).view(-1), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        p = predict(model, val_dl)
        val_ap = average_precision_score(labels[va], p)
        val_acc = ((p > 0.5) == labels[va]).mean()
        improved = val_ap > best_ap
        if improved:
            best_ap = val_ap
            torch.save({"model": model.state_dict(), "kind": args.kind, "t": args.t,
                        "source": source, "split_set": args.split_set, "mean": mean, "std": std}, ckpt)
        print(f"epoch {epoch + 1}/{args.epochs}  loss {np.mean(losses):.4f}  val acc {val_acc:.4f}  "
              f"val AP {val_ap:.4f}  {time.time() - t0:.0f}s{'  *saved' if improved else ''}", flush=True)

    model.load_state_dict(torch.load(ckpt)["model"])
    scores = predict(model, loader(te, False))
    test = index.iloc[te]
    out = paths["scores"] / f"{name}_{source}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": test.path.values, "score": scores}).to_csv(out, index=False)

    from evaluate import evaluate_predictions, save_results  # team evaluator + metrics.py
    res = evaluate_predictions(test.label.values, scores, test.generator.values, name, source)
    save_results(res, paths["results"])
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
