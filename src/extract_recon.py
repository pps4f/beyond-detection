"""Person 3: cache SD 1.5 single-step reconstruction error maps (run once per timestep).

Uses the team split, data/splits.csv.
Default subset (what the recon track needs): every generator's test split plus
train/val of the two training sources (SD 1.4, ProGAN). --all does every row of the split file.

Writes features/recon/t{t}/
  latent.npy  float16 [N, 4, 32, 32]   |z0 - z0_hat|
  pixel.npy   float16 [N, 3, 256, 256] |x - decode(z0_hat)|, x in 0-1
  index.csv   path, label, generator, split of each row
  done.txt    rows finished so far (re-running resumes from here)

Usage: python src/extract_recon.py [--t 50] [--all]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from recon_model import SPLIT_SETS, ReconErrorPipeline, split_paths

ROOT = Path(__file__).resolve().parent.parent


class Images(Dataset):
    """0-1 image tensors, the team model interface input."""

    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return to_tensor(Image.open(ROOT / self.paths[i]).convert("RGB"))


def select_rows(paths, all_rows):
    df = pd.read_csv(paths["csv"])
    if not all_rows:
        df = df[(df.split == "test") | df.generator.isin(paths["sources"].values())]
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=50)
    ap.add_argument("--split_set", default="team", choices=list(SPLIT_SETS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    paths = split_paths(args.split_set, args.t)
    out = paths["features"]
    out.mkdir(parents=True, exist_ok=True)
    df = select_rows(paths, args.all)
    n = len(df)
    done_file = out / "done.txt"
    if (out / "index.csv").exists():
        old = pd.read_csv(out / "index.csv")
        if not old.path.equals(df.path):
            raise SystemExit(f"{out} was made from a different row set; delete it to start over")
        start = int(done_file.read_text())
        mode = "r+"
    else:
        df.to_csv(out / "index.csv", index=False)
        start, mode = 0, "w+"
    if start >= n:
        print("already complete:", n, "rows")
        return
    open_mm = np.lib.format.open_memmap
    latent = open_mm(out / "latent.npy", mode, np.float16, (n, 4, 32, 32))
    pixel = open_mm(out / "pixel.npy", mode, np.float16, (n, 3, 256, 256))

    pipe = ReconErrorPipeline(t=args.t).cuda()
    dl = DataLoader(Images(df.path[start:]), batch_size=args.batch_size,
                    num_workers=args.workers, pin_memory=True)
    i = start
    with torch.no_grad():
        for k, x in enumerate(tqdm(dl, desc=f"recon t={args.t}", mininterval=30)):
            lat, pix = pipe(x.cuda(non_blocking=True))
            if not (torch.isfinite(lat).all() and torch.isfinite(pix).all()):
                raise RuntimeError(f"non-finite error map in rows {i}..{i + len(x)}")
            latent[i:i + len(x)] = lat.half().cpu().numpy()
            pixel[i:i + len(x)] = pix.half().cpu().numpy()
            i += len(x)
            if k % 50 == 0 or i == n:
                latent.flush(), pixel.flush()
                done_file.write_text(str(i))
    print("saved", out, n, "rows")


if __name__ == "__main__":
    main()
