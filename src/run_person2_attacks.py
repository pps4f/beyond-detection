"""Launch the team's unchanged attack evaluator in separate, low-memory jobs.
Run from the repository root. Smoke results are kept separate from report runs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['smoke', 'full'], required=True)
    p.add_argument('--source', choices=['progan', 'sd14', 'both'], default='both')
    p.add_argument('--craft', choices=['clip_linear', 'recon', 'fusion', 'all'], default='all')
    p.add_argument('--per-class', type=int, default=100)
    a = p.parse_args()
    root = Path.cwd()
    script = root / 'src/evaluate_attacks.py'
    if not script.exists():
        p.error('Run from the shared repository root')
    if a.per_class < 1:
        p.error('--per-class must be positive')
    env = dict(os.environ, MKL_THREADING_LAYER='SEQUENTIAL', PYTHONUNBUFFERED='1')
    sources = ['progan', 'sd14'] if a.source == 'both' else [a.source]
    families = ['clip_linear', 'recon', 'fusion'] if a.craft == 'all' else [a.craft]
    count = 1 if a.stage == 'smoke' else a.per_class
    steps = 2 if a.stage == 'smoke' else 10
    budgets = ['8'] if a.stage == 'smoke' else ['2', '4', '8']
    out = root / f'results/person2_attacks_{a.stage}_n{count}'
    out.mkdir(parents=True, exist_ok=True)
    for source in sources:
        for family in families:
            name = f'{family}_{source}'
            output = out / f'{name}.csv'
            if output.exists():
                raise SystemExit(f'{output} already exists. Preserve or move it before rerunning this job; '
                                 'use --source and --craft to select remaining jobs.')
            targets = [f'{f}_{source}' for f in ['clip_linear', 'recon', 'fusion', 'clip_knn']]
            command = [sys.executable, str(script), '--craft', name, '--targets', *targets,
                       '--attacks', 'fgsm', 'pgd', '--eps', *budgets, '--pgd_steps', str(steps),
                       '--per_class', str(count), '--batch_size', '1', '--sd_craft_batch', '1',
                       '--workers', '0', '--out', str(output)]
            paths = ['data/splits.csv', 'configs/detectors.json', 'src/evaluate_attacks.py',
                     'src/attacks.py', 'src/detectors.py', 'src/recon_model.py', 'src/eval_common.py']
            metadata = dict(command=command, stage=a.stage, per_class=count, pgd_steps=steps,
                hashes={f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in paths},
                limitation='Live reconstruction parity unresolved; CLIP uses approximate gradients through preprocessing.')
            output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
            print(f'\nStarting {name}: {a.stage}. Output: {output}', flush=True)
            print(subprocess.list2cmdline(command), flush=True)
            subprocess.run(command, env=env, check=True)
            print(f'Completed {name}', flush=True)
    print('All requested jobs completed.', flush=True)


if __name__ == '__main__':
    main()
