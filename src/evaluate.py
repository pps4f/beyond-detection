"""Shared binary evaluation: 0=real, 1=fake; larger scores mean fake.

Models return one logit per sample ([B] or [B, 1]) by default. Supply
output_type='probabilities' for calibrated fake probabilities. Preprocessing
belongs to the dataset/model adapter, so normalized inputs are accepted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from metrics import binary_metrics

RESULT_COLUMNS = ['model', 'source', 'generator', 'n', 'accuracy', 'AP', 'AUC']


def evaluate_predictions(labels, scores, generators, model_name, source):
    """Evaluate aligned fake probabilities, including cached-feature predictions.

    Every generator must contain both classes, as required by shared metrics.
    Reconstruction errors must be calibrated using training/validation data
    before calling this function; do not fit thresholds on test data.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    generators = np.asarray(generators, dtype=str)
    if labels.ndim != 1 or scores.ndim != 1 or generators.ndim != 1:
        raise ValueError('Labels, scores and generators must be one-dimensional')
    if not len(labels) or not (len(labels) == len(scores) == len(generators)):
        raise ValueError('Expected nonempty, equally sized labels, scores and generators')
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Labels must be 0=real or 1=fake')
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Scores must be finite fake probabilities in [0, 1]')
    rows = []
    for generator in sorted(set(generators)):
        mask = generators == generator
        try:
            metrics = binary_metrics(labels[mask], scores[mask])
        except ValueError as exc:
            raise ValueError(f'Generator {generator!r}: {exc}') from exc
        rows.append(dict(model=model_name, source=source, generator=generator,
                         n=int(mask.sum()), accuracy=metrics['accuracy'],
                         AP=metrics['average_precision'], AUC=metrics['auc']))
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def save_results(results, output_path):
    """Upsert model/source/generator rows; accept the previous CNN CSV schema."""
    output_path = Path(output_path)
    frames = [results]
    if output_path.exists() and output_path.stat().st_size:
        old = pd.read_csv(output_path).rename(columns={
            'architecture': 'model', 'average_precision': 'AP', 'auc': 'AUC'})
        frames.insert(0, old)
    for frame in frames:
        if set(frame.columns) != set(RESULT_COLUMNS):
            raise ValueError(f'Result CSV must have columns {RESULT_COLUMNS}')
    combined = pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
    combined = combined.drop_duplicates(['model', 'source', 'generator'], keep='last')
    combined = combined.sort_values(['model', 'source', 'generator'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)


def _move(inputs, device):
    if torch.is_tensor(inputs):
        return inputs.to(device, non_blocking=True)
    if isinstance(inputs, dict):
        return {key: _move(value, device) for key, value in inputs.items()}
    if isinstance(inputs, (tuple, list)):
        return type(inputs)(_move(value, device) for value in inputs)
    raise TypeError('Model inputs must be tensors or nested tensor containers')


def evaluate_model(model, dataloader, model_name, source, device=None,
                   output_path=None, generator=None, output_type='logits'):
    """Evaluate image, feature, reconstruction or fusion model adapters.

    Shared dataset batches are (inputs, labels); pass generator explicitly.
    Mixed-generator loaders may yield (inputs, labels, generators) or dicts
    with image/images/inputs, label/labels and generator/generators keys.
    Nested inputs are passed as one argument to model(inputs); a fusion
    adapter can unpack them. No generator identity is inferred from row order.
    """
    if output_type not in ('logits', 'probabilities'):
        raise ValueError('output_type must be logits or probabilities')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model.to(device)
    was_training = model.training
    model.eval()
    all_labels, all_scores, all_generators = [], [], []
    try:
        with torch.inference_mode():
            for batch in dataloader:
                if isinstance(batch, dict):
                    inputs = next((batch[k] for k in ('inputs', 'image', 'images') if k in batch), None)
                    labels = next((batch[k] for k in ('label', 'labels') if k in batch), None)
                    names = next((batch[k] for k in ('generator', 'generators') if k in batch), None)
                    if inputs is None or labels is None:
                        raise ValueError('Batch requires inputs/images and labels')
                elif isinstance(batch, (tuple, list)) and len(batch) in (2, 3):
                    inputs, labels = batch[:2]
                    names = batch[2] if len(batch) == 3 else None
                else:
                    raise ValueError('Expected (inputs, labels[, generators]) or a batch dict')
                labels = torch.as_tensor(labels).detach().cpu().numpy()
                if labels.ndim != 1:
                    raise ValueError('Batch labels must have shape [B]')
                if names is None:
                    if generator is None:
                        raise ValueError('Pass generator for batches without generator metadata')
                    names = [generator] * len(labels)
                elif isinstance(names, str):
                    names = [names] * len(labels)
                else:
                    names = list(names)
                if len(names) != len(labels):
                    raise ValueError('Generator count must match batch size')
                if generator is not None and any(str(name) != generator for name in names):
                    raise ValueError('Batch generators disagree with the explicit generator')
                output = model(_move(inputs, device))
                if not torch.is_tensor(output):
                    raise ValueError('Model must return a tensor of binary scores')
                if output.ndim == 2 and output.shape[1] == 1:
                    output = output[:, 0]
                if output.ndim != 1 or len(output) != len(labels):
                    raise ValueError('Model output must have shape [B] or [B, 1]')
                if not torch.isfinite(output).all():
                    raise ValueError('Model output contains NaN or infinity')
                scores = output.float()
                if output_type == 'logits':
                    scores = torch.sigmoid(scores)
                all_labels.extend(labels.tolist())
                all_scores.extend(scores.cpu().tolist())
                all_generators.extend(str(name) for name in names)
    finally:
        model.train(was_training)
    results = evaluate_predictions(all_labels, all_scores, all_generators, model_name, source)
    if output_path is not None:
        save_results(results, output_path)
    return results


def evaluate_generators(model, csv_path, model_name, source, generators=None,
                        device=None, batch_size=64, workers=4, transform=None,
                        output_path=None, output_type='logits'):
    """Use the shared dataset's test split, optionally with model preprocessing."""
    from dataset import ImageCSVDataset
    from torch.utils.data import DataLoader

    frame = pd.read_csv(csv_path)
    if generators is None:
        generators = sorted(frame.loc[frame['split'] == 'test', 'generator'].unique())
    if not len(generators):
        raise ValueError('No test generators selected')
    rows = []
    for generator in generators:
        dataset = ImageCSVDataset(csv_path, split='test', generator=generator, transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
        rows.append(evaluate_model(model, loader, model_name, source, device=device,
                                   generator=generator, output_type=output_type))
    results = pd.concat(rows, ignore_index=True)
    if output_path is not None:
        save_results(results, output_path)
    return results


if __name__ == '__main__':
    # Preserve the existing train_cnn.py and user-facing CNN command.
    from evaluate_cnn import main
    main()
