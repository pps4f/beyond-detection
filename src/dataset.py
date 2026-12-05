"""CSV-backed PyTorch image dataset for prepared real/fake data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(training: bool = False):
    steps = []
    if training:
        steps.extend((transforms.RandomCrop(224), transforms.RandomHorizontalFlip()))
    else:
        steps.append(transforms.CenterCrop(224))
    steps.extend((transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)))
    return transforms.Compose(steps)


class ImageCSVDataset(Dataset):
    """Load images and binary labels from ``path,label,generator,split`` CSV."""

    def __init__(
        self,
        csv_path: str | Path,
        split: str | None = None,
        generator: str | None = None,
        training: bool = False,
        transform=None,
        root: str | Path = ROOT,
    ) -> None:
        frame = pd.read_csv(csv_path)
        required = {"path", "label", "generator", "split"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        if split is not None:
            frame = frame[frame["split"] == split]
        if generator is not None:
            frame = frame[frame["generator"] == generator]
        if frame.empty:
            raise ValueError(f"No rows match split={split!r}, generator={generator!r}")
        self.rows = frame.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform or build_transform(training=training)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        path = Path(str(row.path))
        if not path.is_absolute():
            path = self.root / path
        with Image.open(path) as source:
            image = source.convert("RGB")
        return self.transform(image), int(row.label)
