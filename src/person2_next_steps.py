"""Run from the shared repository root. Commands: setup, check, train, probes, verify-live."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SOURCES = {'progan': 'ProGAN', 'sd14': 'stable_diffusion_v_1_4'}
INPUTS = {'fusion': ['clip', 'recon'], 'clip_mlp': ['clip'], 'recon_mlp': ['recon']}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_zip(archive, root, kit=False):
    with zipfile.ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            if entry.is_dir():
                continue
            target = (root / entry.filename).resolve()
            if not target.is_relative_to(root.resolve()):
                raise ValueError('Archive path escapes repository')
            data = bundle.read(entry)
            if kit and entry.filename == 'src/eval_common.py':
                data = data.replace(b'"splits2.csv"', b'"splits.csv"')
            if kit and entry.filename == 'src/recon_model.py':
                data = data.replace(b'csv="data/splits2.csv"', b'csv="data/splits.csv"')
            if target.exists():
                if kit and entry.filename == 'configs/detectors.json':
                    continue  # Preserve the existing registry; update our entries below.
                if target.read_bytes() != data:
                    raise ValueError(f'Existing file differs; review before replacing: {target}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.partial')
            temporary.write_bytes(data)
            temporary.replace(target)


def load_aligned(root):
    csv = root / 'data/splits.csv'
    manifest = json.loads((root / 'features/clip_vitl14.json').read_text())
    if digest(csv) != manifest['splits_sha256']:
        raise ValueError('CLIP manifest does not match current splits CSV')
    rows = pd.read_csv(csv)
    index = pd.read_csv(root / 'features/recon_vec/index.csv')
    if rows.path.duplicated().any() or index.path.duplicated().any():
        raise ValueError('Duplicate image paths')
    positions = pd.Index(rows.path).get_indexer(index.path)
    if (positions < 0).any():
        raise ValueError('Reconstruction index contains unknown paths')
    for column in ['label', 'generator', 'split']:
        if not np.array_equal(rows.iloc[positions][column].values, index[column].values):
            raise ValueError(f'Metadata mismatch: {column}')
    needed = rows[(rows['split'] == 'test') | rows.generator.isin(SOURCES.values())]
    if not set(needed.path).issubset(set(index.path)):
        raise ValueError('Missing required train/validation/test rows')
    clip = np.load(root / 'features/clip_vitl14.npy', mmap_mode='r')
    if clip.shape != (len(rows), 768):
        raise ValueError('Unexpected CLIP shape')
    aligned = np.asarray(clip[positions], dtype=np.float32)
    if not np.isfinite(aligned).all():
        raise ValueError('Nonfinite CLIP features')
    return index, aligned


def recon_features(root, source, count):
    values = np.load(root / f'features/recon_vec/recon_vec_{source}.npy', mmap_mode='r')
    if values.shape != (count, 512) or not np.isfinite(values).all():
        raise ValueError('Invalid reconstruction features')
    return values


def setup(root):
    branch = subprocess.check_output(['git', '-C', str(root), 'branch', '--show-current'], text=True).strip()
    if not branch or branch in ('main', 'master'):
        raise ValueError('Switch to your feature branch before setup')
    install_zip(root.parent / 'evaluation_kit.zip', root, kit=True)
    install_zip(root / 'features/recon_vec_for_person2.zip', root)
    index, _ = load_aligned(root)
    registry_path = root / 'configs/detectors.json'
    registry = json.loads(registry_path.read_text())
    for tag, source in SOURCES.items():
        registry[f'clip_knn_{tag}'].update(features='features/clip_vitl14.npy', index='data/splits.csv')
        for method in INPUTS:
            registry[f'{method}_{tag}'] = dict(
                owner='Person 2', kind='fusion', model=method, source=source,
                checkpoint=f'checkpoints/{method}_{source}.pt', recon=f'recon_{tag}')
    registry_path.write_text(json.dumps(registry, indent=2) + '\n')
    print(f'Setup complete on {branch}. Aligned {len(index):,} rows by path.')


def score(head, features, device):
    head.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(features), 1024):
            batch = torch.from_numpy(features[start:start + 1024]).to(device)
            scores.append(torch.sigmoid(head(batch).flatten()).cpu().numpy())
    return np.concatenate(scores)


def train(root, args):
    from metrics import binary_metrics
    from evaluate import evaluate_predictions, save_results

    source = SOURCES[args.source]
    rows, clip = load_aligned(root)
    recon = recon_features(root, source, len(rows))
    train_mask = ((rows['split'] == 'train') & (rows.generator == source)).to_numpy()
    val_mask = ((rows['split'] == 'val') & (rows.generator == source)).to_numpy()
    test_mask = (rows['split'] == 'test').to_numpy()
    for mask in [train_mask, val_mask]:
        if set(rows.label[mask]) != {0, 1}:
            raise ValueError('Source train/validation requires both labels')
    device = torch.device(args.device)
    for method, inputs in INPUTS.items():
        checkpoint = root / f'checkpoints/{method}_{source}.pt'
        if checkpoint.exists():
            raise ValueError(f'Checkpoint exists; preserve or rename before rerunning: {checkpoint}')
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        parts = [clip if name == 'clip' else recon for name in inputs]
        features = np.concatenate(parts, axis=1).astype(np.float32)
        mean = features[train_mask].mean(axis=0)
        std = features[train_mask].std(axis=0)
        std[std < 1e-6] = 1.0
        features = (features - mean) / std
        head = nn.Sequential(nn.Linear(features.shape[1], 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.from_numpy(features[train_mask]),
                            torch.tensor(rows.label[train_mask].values, dtype=torch.float32)),
                            batch_size=256, shuffle=True, num_workers=0)
        best_ap = -1.0
        for epoch in range(args.epochs):
            head.train()
            for x, y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(head(x.to(device)).flatten(), y.to(device))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
            validation = score(head, features[val_mask], device)
            ap = binary_metrics(rows.label[val_mask], validation)['average_precision']
            print(f'{method} {source} epoch {epoch + 1}/{args.epochs} val AP={ap:.5f}', flush=True)
            if ap > best_ap:
                best_ap = ap
                state = dict(state_dict={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                             inputs=inputs, hidden=256, mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                             source=source, epoch=epoch + 1, val_ap=ap, seed=args.seed,
                             lr=args.lr, weight_decay=1e-4, batch_size=256, epochs=args.epochs,
                             splits_sha256=digest(root / 'data/splits.csv'),
                             recon_manifest=json.loads((root / 'features/recon_vec/manifest.json').read_text()))
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix('.partial')
        torch.save(state, temporary)
        temporary.replace(checkpoint)
        restored = torch.load(checkpoint, map_location='cpu', weights_only=True)
        head.load_state_dict(restored['state_dict'])
        probabilities = score(head, features[test_mask], device)
        results = evaluate_predictions(rows.label[test_mask], probabilities, rows.generator[test_mask], method, source)
        save_results(results, root / 'results/fusion_crossgen.csv')
        print(results.to_string(index=False), flush=True)
        print(f'Saved {checkpoint}', flush=True)


def probes(root):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    rows, clip = load_aligned(root)
    for source in SOURCES.values():
        path = root / f'checkpoints/clip_vitl14_linear_{source}.pkl'
        if path.exists():
            raise ValueError(f'Checkpoint already exists: {path}')
        mask = ((rows['split'] == 'train') & (rows.generator == source)).to_numpy()
        model = LogisticRegression(C=1, max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(clip[mask], rows.label[mask])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.partial')
        joblib.dump(model, temporary)
        temporary.replace(path)
        np.testing.assert_allclose(model.predict_proba(clip[:8]), joblib.load(path).predict_proba(clip[:8]))
        print(f'Saved {path}', flush=True)


def verify_live(root, args):
    from detectors import load_detectors
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    rows, clip = load_aligned(root)
    source = SOURCES[args.source]
    cached = recon_features(root, source, len(rows))
    ids = rows[rows['split'] == 'test'].groupby(['generator', 'label']).head(1).index.to_numpy()
    name = f'fusion_{args.source}'
    detector = load_detectors([name], device=args.device)[name]
    clip_actual, recon_actual, logits = [], [], []
    with torch.no_grad():
        for i in ids:
            with Image.open(root / rows.path.iloc[i]) as image:
                x = to_tensor(image.convert('RGB')).unsqueeze(0).to(args.device)
            clip_actual.append(detector.encoder(x).cpu().numpy())
            recon_actual.append(detector.recon.features(x)[0].cpu().numpy())
            logits.append(detector(x).cpu().numpy())
    for label, actual, expected in [('CLIP', np.concatenate(clip_actual), clip[ids]),
                                     ('reconstruction', np.concatenate(recon_actual), cached[ids])]:
        relative = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-12)
        print(f'{label}: relative feature error={relative:.6g}', flush=True)
        if not np.isfinite(actual).all() or relative > 0.01:
            raise ValueError(f'{label} live/cache mismatch exceeds 1%; investigate preprocessing/weights')
    state = torch.load(root / f'checkpoints/fusion_{source}.pt', map_location='cpu', weights_only=True)
    head = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(), nn.Linear(256, 1))
    head.load_state_dict(state['state_dict'])
    z = torch.from_numpy(np.concatenate([clip[ids], cached[ids]], axis=1))
    with torch.no_grad():
        expected_prob = torch.sigmoid(head((z - state['mean']) / state['std']).flatten()).numpy()
    actual_prob = torch.sigmoid(torch.from_numpy(np.concatenate(logits))).numpy()
    error = float(np.max(np.abs(actual_prob - expected_prob)))
    print(f'Maximum fusion probability difference={error:.6g}')
    if error > 0.01:
        raise ValueError('Fusion probabilities differ by more than 0.01; investigate before evaluation')
    print(f'Live/cache smoke check passed on {len(ids)} images. Review errors before full runs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['setup', 'check', 'train', 'probes', 'verify-live'])
    parser.add_argument('--source', choices=list(SOURCES), default='progan')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=747)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    root = Path.cwd()
    if not (root / 'src/evaluate.py').exists():
        raise ValueError('Run from the shared repository root')
    if args.epochs < 1:
        raise ValueError('epochs must be positive')
    sys.path.insert(0, str(root / 'src'))
    if args.command == 'setup':
        setup(root)
    elif args.command == 'check':
        rows, clip = load_aligned(root)
        for source in SOURCES.values():
            recon_features(root, source, len(rows))
        print(f'PASS: {len(rows):,} aligned rows, CLIP {clip.shape}, recon 512 columns per source')
        print(rows.groupby(['generator', 'split']).size().to_string())
    elif args.command == 'train':
        train(root, args)
    elif args.command == 'probes':
        probes(root)
    else:
        verify_live(root, args)


if __name__ == '__main__':
    main()
