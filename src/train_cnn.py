"""Train the ResNet-50 and EfficientNet-B0 cross-generator baselines."""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import ImageCSVDataset
from metrics import binary_metrics
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ("stable_diffusion_v_1_4", "ProGAN")
ARCHITECTURES = ("resnet50", "efficientnet_b0")
SEED = 747


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(csv_path: Path, source: str, split: str, batch_size: int,
                workers: int, shuffle: bool) -> DataLoader:
    dataset = ImageCSVDataset(csv_path, split=split, generator=source, training=shuffle)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)


def train_one(args, source: str, architecture: str, device: torch.device) -> Path:
    seed_everything(args.seed)
    train_loader = make_loader(args.csv, source, "train", args.batch_size, args.workers, True)
    val_loader = make_loader(args.csv, source, "val", args.batch_size, args.workers, False)
    model = build_model(architecture, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_ap = -1.0
    checkpoint_path = args.checkpoint_dir / f"{architecture}_{source}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(images).reshape(-1)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item() * labels.size(0)

        model.eval()
        val_labels, val_scores = [], []
        with torch.inference_mode():
            for images, labels in val_loader:
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    logits = model(images.to(device, non_blocking=True)).reshape(-1)
                val_scores.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
                val_labels.extend(labels.numpy().tolist())
        val_ap = binary_metrics(val_labels, val_scores)["average_precision"]
        mean_loss = epoch_loss / len(train_loader.dataset)
        print(f"{architecture} / {source} epoch {epoch + 1}/{args.epochs}: "
              f"loss={mean_loss:.5f} val_AP={val_ap:.5f}", flush=True)
        if val_ap > best_ap:
            best_ap = val_ap
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": architecture,
                "source": source,
                "epoch": epoch + 1,
                "val_ap": val_ap,
                "seed": args.seed,
            }, checkpoint_path)
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/splits.csv")
    parser.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES)
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES,
                        default=ARCHITECTURES)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "results/checkpoints")
    parser.add_argument("--results", type=Path, default=ROOT / "results/cnn_crossgen.csv")
    parser.add_argument("--no-evaluate", action="store_true",
                        help="Train only; skip cross-generator evaluation")
    args = parser.parse_args()
    if not args.csv.exists():
        raise SystemExit(f"Missing splits CSV: {args.csv}; run python src/prepare_data.py first")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    for source in args.sources:
        for architecture in args.architectures:
            checkpoint = train_one(args, source, architecture, device)
            if not args.no_evaluate:
                command = [sys.executable, str(Path(__file__).with_name("evaluate.py")),
                           "--checkpoint", str(checkpoint), "--architecture", architecture,
                           "--source", source, "--csv", str(args.csv), "--output", str(args.results)]
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
