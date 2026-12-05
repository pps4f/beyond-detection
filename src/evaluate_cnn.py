"""Load CNN checkpoints and run the shared cross-generator evaluator."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from evaluate import evaluate_generators
from models import build_model

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--architecture', choices=('resnet50', 'efficientnet_b0'), required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--csv', type=Path, default=ROOT / 'data/splits.csv')
    parser.add_argument('--generator', action='append')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    model = build_model(args.architecture)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    results = evaluate_generators(
        model, args.csv, args.architecture, args.source, generators=args.generator,
        device=args.device, batch_size=args.batch_size, workers=args.workers,
        output_path=args.output)
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
