"""Extract frozen normalized CLIP ViT-L/14 features in shared splits.csv order."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import ImageCSVDataset

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = 'ViT-L-14-quickgelu'
PRETRAINED = 'openai'
EXPECTED_DIM = 768


def extract_clip_features(split_file='data/splits.csv', output_file='features/clip_vitl14.npy',
                          batch_size=16, num_workers=0, device=None):
    import open_clip

    split_path, output_path = ROOT / split_file, ROOT / output_file
    if output_path.suffix != '.npy':
        raise ValueError('Feature output must end in .npy')
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model.to(device).eval().requires_grad_(False)
    if model.visual.output_dim != EXPECTED_DIM:
        raise ValueError(f'Expected {EXPECTED_DIM} CLIP features')
    # No filtering or shuffling: every feature stays aligned with the CSV row.
    dataset = ImageCSVDataset(split_path, transform=preprocess)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == 'cuda')
    features = np.empty((len(dataset), EXPECTED_DIM), dtype=np.float32)
    offset = 0
    with torch.inference_mode():
        for images, _ in loader:
            embeddings = model.encode_image(images.to(device, non_blocking=True)).float()
            norms = embeddings.norm(dim=-1, keepdim=True)
            if not torch.isfinite(embeddings).all() or (norms <= 0).any():
                raise ValueError('CLIP produced invalid or zero embeddings')
            values = (embeddings / norms).cpu().numpy()
            features[offset:offset + len(values)] = values
            offset += len(values)
    if offset != len(dataset) or not np.isfinite(features).all():
        raise ValueError('Incomplete or nonfinite CLIP feature matrix')
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != split_hash:
        raise ValueError('Splits CSV changed during extraction; retry with stable splits')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, features)
    output_path.with_suffix('.json').write_text(json.dumps({
        'model': MODEL_NAME, 'pretrained': PRETRAINED, 'normalized': True,
        'splits_sha256': split_hash, 'rows': len(dataset), 'embedding_dim': EXPECTED_DIM,
    }, indent=2), encoding='utf-8')
    print(f'Saved {features.shape} features to {output_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', default='data/splits.csv')
    parser.add_argument('--output', default='features/clip_vitl14.npy')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    extract_clip_features(args.splits, args.output, args.batch_size, args.num_workers, args.device)


if __name__ == '__main__':
    main()
