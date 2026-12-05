"""Summarize cached pixel reconstruction errors for the Table V analysis.

The script selects a deterministic, balanced test subset independently for each
generator and label, then reports the mean absolute pixel error in 8-bit units.

Arguments:
    --t: Diffusion timestep whose cached pixel errors should be read.
    --per-class: Number of images to sample per generator and label.
    --seed: Integer included in the deterministic path ranking.
    --output: CSV path for the summary table.

Returns:
    A CSV with real/fake mean error, fake-to-real error ratio, and sample counts
    for each generator.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    """Load cached maps, sample balanced test rows, and save the summary CSV.

    Returns:
        None. Writes the requested CSV and prints its path.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t", type=int, default=50)
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "recon_error_summary.csv")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")

    cache = ROOT / "features" / "recon" / f"t{args.t}"
    index_path, maps_path = cache / "index.csv", cache / "pixel.npy"
    if not index_path.exists() or not maps_path.exists():
        parser.error(f"missing reconstruction cache; run src/extract_recon.py --t {args.t} first")

    index = pd.read_csv(index_path)
    if not {"path", "label", "generator", "split"}.issubset(index.columns):
        parser.error(f"unexpected cache index columns in {index_path}")
    test = index[index.split == "test"].copy()
    test["_rank"] = [hashlib.sha1(f"{args.seed}:{path}".encode()).hexdigest() for path in test.path]
    selected = test.sort_values("_rank").groupby(["generator", "label"], sort=True).head(args.per_class)
    counts = selected.groupby(["generator", "label"]).size()
    if len(counts) != test.generator.nunique() * 2 or (counts != args.per_class).any():
        parser.error("not enough test rows for every generator and label")

    errors = np.load(maps_path, mmap_mode="r")
    if errors.shape != (len(index), 3, 256, 256):
        parser.error(f"unexpected pixel cache shape {errors.shape}; expected {(len(index), 3, 256, 256)}")
    means = {}
    for label, group in selected.groupby("label"):
        positions = group.index.to_numpy()
        means[int(label)] = np.asarray(errors[positions], dtype=np.float32).mean(axis=(1, 2, 3)) * 255
    selected = selected.copy()
    selected["error_255"] = np.nan
    for label, group in selected.groupby("label"):
        selected.loc[group.index, "error_255"] = means[int(label)]

    rows = []
    for generator, group in selected.groupby("generator", sort=True):
        real = group.loc[group.label == 0, "error_255"]
        fake = group.loc[group.label == 1, "error_255"]
        real_mean, fake_mean = float(real.mean()), float(fake.mean())
        rows.append(dict(generator=generator, n_real=len(real), n_fake=len(fake),
                         real_error_255=real_mean, fake_error_255=fake_mean,
                         fake_real_ratio=fake_mean / real_mean))
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {len(rows)} generator summaries to {output}")


if __name__ == "__main__":
    main()
