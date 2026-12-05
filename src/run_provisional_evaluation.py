"""Audit cached/live predictions and run the team's post-processing protocol.

Run from the team repository root. Outputs go only to --output-dir.
All conditions share the same live preprocessing, checkpoint files and image IDs.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

# Use the supported MKL threading mode before loading NumPy or PyTorch.
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import numpy as np
import pandas as pd
import torch


def sha256(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def save_csv(frame, path):
    temporary = path.with_suffix('.partial')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--per-class', type=int, default=250)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    root = Path.cwd()
    sys.path.insert(0, str(root / 'src'))
    from detectors import load_detectors, registry
    from eval_common import eval_subset, loader, metric_rows, predict
    from robustness import PERTURBATIONS
    from person2_next_steps import load_aligned, recon_features
    from evaluate import evaluate_predictions

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = [f'{method}_{source}' for source in ['progan', 'sd14']
             for method in ['clip_linear', 'clip_knn', 'fusion', 'clip_mlp', 'recon_mlp']]
    config = registry()
    rows = eval_subset(args.per_class)
    if len(rows) != args.per_class * 18:
        raise ValueError('Expected equal counts for nine generators and two labels')
    hashes = {}
    for name in names + ['recon_progan', 'recon_sd14']:
        if 'checkpoint' in config[name]:
            path = root / config[name]['checkpoint']
            hashes[config[name]['checkpoint']] = sha256(path)
    for filename in ['detectors.py', 'eval_common.py', 'recon_model.py', 'robustness.py', 'metrics.py', 'evaluate.py']:
        hashes['src/' + filename] = sha256(root / 'src' / filename)
    hashes['data/splits.csv'] = sha256(root / 'data/splits.csv')
    metadata = dict(status='provisional', reason='Reconstruction export/live numerical mismatch remains unresolved.',
                    models=names, per_class=args.per_class, batch_size=args.batch_size, seed=0,
                    checkpoint_and_code_hashes=hashes, registry={n: config[n] for n in names},
                    packages={p: importlib.metadata.version(p) for p in
                              ['torch', 'torchvision', 'numpy', 'pandas', 'diffusers', 'transformers', 'open_clip_torch']},
                    gpu=torch.cuda.get_device_name(), mkl_threading_layer=os.environ['MKL_THREADING_LAYER'])
    manifest = output / 'run_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError('Output directory belongs to a different configuration; use a new directory')
    manifest.write_text(json.dumps(metadata, indent=2))
    save_csv(rows, output / 'test_manifest.csv')
    detectors = load_detectors(names)
    print(f'Loaded {len(names)} detectors for {len(rows)} images on {metadata["gpu"]}', flush=True)

    all_metrics = []
    for perturbation, settings in PERTURBATIONS.items():
        for severity, transform in settings.items():
            started = time.time()
            score_path = output / f'scores_{perturbation}_{severity}.npz'
            if score_path.exists():
                with np.load(score_path) as archive:
                    probabilities = {name: archive[name].copy() for name in names}
                print(f'Resuming from {score_path.name}', flush=True)
            else:
                batches = {name: [] for name in names}
                for batch_index, (x, _, _) in enumerate(loader(rows, transform, args.batch_size, workers=0)):
                    scores = predict(detectors, x.cuda())
                    for name, value in scores.items():
                        batches[name].append(value.numpy())
                    if batch_index % 50 == 0:
                        print(f'{perturbation} {severity}: {min((batch_index+1)*args.batch_size,len(rows))}/{len(rows)} images, {time.time()-started:.0f}s', flush=True)
                probabilities = {name: np.concatenate(values) for name, values in batches.items()}
                with score_path.with_suffix('.partial').open('wb') as stream:
                    np.savez_compressed(stream, **probabilities)
                score_path.with_suffix('.partial').replace(score_path)
            for values in probabilities.values():
                if values.shape != (len(rows),) or not np.isfinite(values).all():
                    raise ValueError('Invalid prediction array')
            metrics = metric_rows(detectors, probabilities, rows, perturbation=perturbation, severity=float(severity))
            all_metrics.append(metrics)
            save_csv(pd.concat(all_metrics, ignore_index=True), output / 'robustness.csv')
            print(f'Finished {perturbation} {severity} in {time.time()-started:.0f}s', flush=True)

            if perturbation == 'clean':
                index, clip = load_aligned(root)
                positions = pd.Index(index.path).get_indexer(rows.path)
                if (positions < 0).any():
                    raise ValueError('Audit subset absent from cached features')
                comparison, audit_scores = [], []
                for source_tag, source in [('progan', 'ProGAN'), ('sd14', 'stable_diffusion_v_1_4')]:
                    recon = recon_features(root, source, len(index))
                    for method in ['fusion', 'clip_mlp', 'recon_mlp']:
                        name = f'{method}_{source_tag}'
                        detector = detectors[name]
                        parts = [clip[positions] if part == 'clip' else np.asarray(recon[positions])
                                 for part in detector.inputs]
                        cached = np.concatenate(parts, axis=1).astype(np.float32)
                        scores = []
                        with torch.no_grad():
                            for start in range(0, len(cached), 512):
                                features = torch.from_numpy(cached[start:start+512]).cuda()
                                logits = detector.head((features-detector.mu)/detector.sd)
                                scores.append(torch.sigmoid(logits.flatten()).cpu().numpy())
                        cached_scores = np.concatenate(scores)
                        live_scores = probabilities[name]
                        audit_scores.append(rows.assign(detector=name, cached_score=cached_scores,
                                                       live_score=live_scores))
                        cached_metrics = evaluate_predictions(rows.label, cached_scores, rows.generator, detector.model, source)
                        live_metrics = evaluate_predictions(rows.label, live_scores, rows.generator, detector.model, source)
                        for generator in rows.generator.unique():
                            mask = (rows.generator == generator).to_numpy()
                            differences = np.abs(live_scores[mask]-cached_scores[mask])
                            entry = dict(detector=name, source=source, generator=generator, n=int(mask.sum()),
                                         disagreements=int(np.sum((live_scores[mask]>=.5)!=(cached_scores[mask]>=.5))),
                                         mean_abs_probability_diff=float(differences.mean()),
                                         max_abs_probability_diff=float(differences.max()))
                            for metric in ['accuracy', 'AP', 'AUC']:
                                old = float(cached_metrics.loc[cached_metrics.generator == generator, metric].iloc[0])
                                new = float(live_metrics.loc[live_metrics.generator == generator, metric].iloc[0])
                                entry['cached_'+metric], entry['live_'+metric] = old, new
                                entry['delta_'+metric] = new-old
                            comparison.append(entry)
                save_csv(pd.DataFrame(comparison), output / 'cached_live_comparison.csv')
                save_csv(pd.concat(audit_scores, ignore_index=True), output / 'cached_live_predictions.csv')
                print('Saved cached/live audit for all six MLP heads', flush=True)
    print('COMPLETE: 10 detectors x 7 conditions x 9 generators = 630 metric rows', flush=True)


if __name__ == '__main__':
    main()
