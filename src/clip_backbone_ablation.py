"""Run from the shared repo root. Separate outputs; never edits the registry.

extract: cache OpenAI ViT-B/32 features. evaluate: refit identical linear probes
for B/32 and existing L/14 on both sources, using the full shared test split.
This compares pretrained backbone configurations (size AND patch size).
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))
SOURCES = ['ProGAN', 'stable_diffusion_v_1_4']
ARCHES = {'vitb32': ('ViT-B-32-quickgelu', 512),
          'vitl14': ('ViT-L-14-quickgelu', 768)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(args):
    import numpy as np
    import torch
    import open_clip
    from torch.utils.data import DataLoader
    from dataset import ImageCSVDataset
    csv = ROOT / 'data/splits.csv'
    fingerprint = digest(csv)
    dest = ROOT / 'features/clip_vitb32.npy'
    if dest.exists() or dest.with_suffix('.json').exists():
        raise SystemExit('B/32 cache already exists. Preserve it; inspect before replacing.')
    arch, dim = ARCHES['vitb32']
    model, _, transform = open_clip.create_model_and_transforms(arch, pretrained='openai')
    model.to(args.device).eval().requires_grad_(False)
    assert model.visual.output_dim == dim
    data = ImageCSVDataset(csv, transform=transform)
    batches = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix('.partial.npy')
    features = np.lib.format.open_memmap(temporary, mode='w+', dtype='float32', shape=(len(data), dim))
    offset = 0
    with torch.inference_mode():
        for batch, (images, _) in enumerate(batches):
            z = model.encode_image(images.to(args.device)).float()
            norm = z.norm(dim=-1, keepdim=True)
            if not torch.isfinite(z).all() or (norm <= 0).any():
                raise RuntimeError('Invalid CLIP features')
            z = (z / norm).cpu().numpy()
            features[offset:offset + len(z)] = z
            offset += len(z)
            if batch % 100 == 0:
                print(f'Extracted {offset:,}/{len(data):,}', flush=True)
    assert offset == len(data) and digest(csv) == fingerprint
    features.flush()
    del features
    temporary.replace(dest)
    dest.with_suffix('.json').write_text(json.dumps(dict(model=arch, pretrained='openai',
        normalized=True, splits_sha256=fingerprint, rows=offset, embedding_dim=dim), indent=2))
    print('Saved', dest, flush=True)


def evaluate(args):
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from evaluate import evaluate_predictions
    csv = ROOT / 'data/splits.csv'
    rows = pd.read_csv(csv)
    fingerprint = digest(csv)
    out = ROOT / 'results/clip_backbone_ablation'
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for tag, (arch, dim) in ARCHES.items():
        path = ROOT / f'features/clip_{tag}.npy'
        meta = json.loads(path.with_suffix('.json').read_text())
        expected = dict(model=arch, pretrained='openai', normalized=True,
                        splits_sha256=fingerprint, rows=len(rows), embedding_dim=dim)
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Cache metadata mismatch: {path}')
        x = np.load(path, mmap_mode='r')
        assert x.shape == (len(rows), dim)
        for source in SOURCES:
            train = ((rows.split == 'train') & (rows.generator == source)).to_numpy()
            assert set(rows.loc[train, 'label']) == {0, 1}
            print(f'Fitting {tag}, {source}, {train.sum():,} training rows', flush=True)
            clf = LogisticRegression(C=1, max_iter=1000)
            clf.fit(x[train], rows.loc[train, 'label'])
            if clf.n_iter_.max() >= 1000:
                raise RuntimeError('Probe did not converge; revise iterations equally for both backbones')
            with (out / f'{tag}_{source}.pkl').open('wb') as f:
                pickle.dump(clf, f)
            for generator, group in rows[rows.split == 'test'].groupby('generator'):
                ids = group.index.to_numpy()
                p = np.concatenate([clf.predict_proba(x[ids[i:i+256]])[:, list(clf.classes_).index(1)]
                                    for i in range(0, len(ids), 256)])
                results.append(evaluate_predictions(group.label, p, group.generator,
                               f'clip_{tag}_linear', source))
            print('Finished', tag, source, flush=True)
    result = pd.concat(results, ignore_index=True)
    result.to_csv(out / 'crossgen.csv', index=False)
    unseen = result[result.generator != result.source]
    unseen.groupby(['model', 'source'])[['accuracy', 'AP', 'AUC']].mean().reset_index().to_csv(
        out / 'unseen_macro.csv', index=False)
    result[result.generator == result.source].to_csv(out / 'in_distribution.csv', index=False)
    (out / 'protocol.json').write_text(json.dumps(dict(splits_sha256=fingerprint,
        architectures=ARCHES, pretrained='openai', C=1, max_iter=1000,
        training='source train only', evaluation='full shared test; unseen macro excludes source'), indent=2))
    print('Saved results to', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['extract', 'evaluate'])
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not (ROOT / 'src/dataset.py').exists():
        parser.error('Run from the shared repository root')
    (extract if args.stage == 'extract' else evaluate)(args)
