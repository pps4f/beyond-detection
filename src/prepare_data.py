"""Prepare GenImage and ProGAN images and create deterministic data splits."""

from __future__ import annotations

import argparse
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW_GENIMAGE = ROOT / "data/raw/genimage/data"
RAW_PROGAN = ROOT / "data/raw/progan"
PROCESSED = ROOT / "data/processed"
SPLITS_CSV = ROOT / "data/splits.csv"
SEED = 747
SPLIT_FRACS = (0.8, 0.1, 0.1)
GENIMAGE_GENERATORS = (
    "ADM", "BigGAN", "glide", "Midjourney", "stable_diffusion_v_1_4",
    "stable_diffusion_v_1_5", "VQDM", "wukong",
)


def standardize_image(image: Image.Image) -> Image.Image:
    """Resize short edge to 256, center-crop to 256 square, convert to RGB."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if min(width, height) == 0:
        raise ValueError(f"Invalid image dimensions: {image.size}")
    scale = 256 / min(width, height)
    size = (max(256, round(width * scale)), max(256, round(height * scale)))
    image = image.resize(size, Image.Resampling.BICUBIC)
    left = (image.width - 256) // 2
    top = (image.height - 256) // 2
    return image.crop((left, top, left + 256, top + 256))


def stable_image_path(generator: str, origin: str) -> Path:
    digest = hashlib.sha256(origin.encode("utf-8")).hexdigest()
    return PROCESSED / generator / f"{digest}.jpg"


def save_image_bytes(data: bytes, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(data)) as image:
        standardized = standardize_image(image)
        standardized.save(destination, format="JPEG", quality=95)


def save_image_file(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        standardized = standardize_image(image)
        standardized.save(destination, format="JPEG", quality=95)


def _process_genimage_item(item: tuple[bytes, Path, str, int, str]) -> dict:
    image_data, destination, generator, label, origin = item
    save_image_bytes(image_data, destination)
    return {
        "path": destination.relative_to(ROOT).as_posix(),
        "label": label,
        "generator": generator,
        "source_split": origin.split("/", 2)[1],
    }


def process_genimage(raw_root: Path, output_root: Path, workers: int) -> list[dict]:
    """Read available Arrow shards. Import datasets lazily for a useful error."""
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError("Install 'datasets' to read GenImage Arrow shards") from exc

    records: list[dict] = []
    executor = ThreadPoolExecutor(max_workers=workers)
    for original_split in ("train", "val", "validation", "test"):
        split_dir = raw_root / original_split
        if not split_dir.exists():
            continue
        for generator in GENIMAGE_GENERATORS:
            for shard in sorted((split_dir / generator).glob("*.arrow")):
                dataset = Dataset.from_file(str(shard))
                batch = []
                for row_index, row in enumerate(dataset):
                    label = int(row["label"])
                    if label not in (0, 1):
                        raise ValueError(f"Unexpected label {label} in {shard}")
                    origin = f"genimage/{original_split}/{generator}/{shard.name}/{row_index}"
                    destination = output_root / generator / f"{hashlib.sha256(origin.encode()).hexdigest()}.jpg"
                    image_data = row["image"]
                    if isinstance(image_data, dict):
                        image_data = image_data.get("bytes")
                    if not image_data:
                        raise ValueError(f"Missing image bytes in {shard} row {row_index}")
                    batch.append((image_data, destination, generator, label, origin))
                    if len(batch) == 256:
                        records.extend(executor.map(_process_genimage_item, batch))
                        batch.clear()
                if batch:
                    records.extend(executor.map(_process_genimage_item, batch))
                print(f"Processed {shard}", flush=True)
    executor.shutdown()
    return records


def process_progan(progan_root: Path, output_root: Path) -> list[dict]:
    records: list[dict] = []
    roots = (
        ("progan_val", progan_root / "progan_val"),
        ("progan_testset", progan_root / "progan_testset" / "progan"),
    )
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for split_name, split_root in roots:
        if not split_root.exists():
            continue
        for class_dir in sorted(split_root.glob("**/0_real")) + sorted(split_root.glob("**/1_fake")):
            label = 0 if class_dir.name == "0_real" else 1
            for source in sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in extensions):
                relative = source.relative_to(split_root).as_posix()
                origin = f"progan/{split_name}/{relative}"
                destination = output_root / "ProGAN" / f"{hashlib.sha256(origin.encode()).hexdigest()}.jpg"
                save_image_file(source, destination)
                records.append({
                    "path": destination.relative_to(ROOT).as_posix(),
                    "label": label,
                    "generator": "ProGAN",
                    "source_split": split_name,
                })
        print(f"Processed ProGAN {split_name}", flush=True)
    return records


def stratified_splits(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Assign an 80/10/10 split per generator and label."""
    result = []
    for generator, group in frame.groupby("generator", sort=True):
        if group["label"].nunique() != 2:
            raise ValueError(f"Generator {generator} does not have both binary labels")
        parts = {name: [] for name in ("train", "val", "test")}
        for label, class_rows in group.groupby("label", sort=True):
            shuffled = class_rows.sample(frac=1, random_state=seed + int(label))
            n = len(shuffled)
            train_end = int(n * SPLIT_FRACS[0])
            val_end = train_end + int(n * SPLIT_FRACS[1])
            # Put rounding remainder in test so every record is assigned once.
            parts["train"].append(shuffled.iloc[:train_end])
            parts["val"].append(shuffled.iloc[train_end:val_end])
            parts["test"].append(shuffled.iloc[val_end:])
        for name, class_parts in parts.items():
            part = pd.concat(class_parts)
            copy = part[["path", "label", "generator"]].copy()
            copy["split"] = name
            result.append(copy)
    return pd.concat(result, ignore_index=True).sort_values(
        ["generator", "split", "path"], kind="stable"
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genimage-root", type=Path, default=RAW_GENIMAGE)
    parser.add_argument("--progan-root", type=Path, default=RAW_PROGAN)
    parser.add_argument("--output-root", type=Path, default=PROCESSED)
    parser.add_argument("--csv", type=Path, default=SPLITS_CSV)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    args.csv = args.csv.resolve()
    try:
        args.output_root.relative_to(ROOT)
    except ValueError as exc:
        raise SystemExit("--output-root must be inside the repository so CSV paths stay portable") from exc
    if not args.genimage_root.exists() and not args.progan_root.exists():
        raise SystemExit("Neither GenImage nor ProGAN raw data was found")
    records = process_genimage(args.genimage_root, args.output_root, args.workers)
    records.extend(process_progan(args.progan_root, args.output_root))
    if not records:
        raise SystemExit("No supported GenImage Arrow shards or ProGAN images found")
    frame = stratified_splits(pd.DataFrame(records), args.seed)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.csv, index=False)
    print(f"Wrote {len(frame):,} rows to {args.csv}")
    print(frame.groupby(["generator", "split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
