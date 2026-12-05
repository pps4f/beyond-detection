#!/usr/bin/env bash
# Person 3 track on the team split (data/splits.csv): extract SD 1.5 reconstruction error maps
# (t=50), then train the four detectors. Extraction resumes where it stopped. Logs in results/logs/.
set -e
cd "$(dirname "$0")/.."
mkdir -p results/logs
python -u src/extract_recon.py --t 50 2>&1 | grep -v -i warn | tee results/logs/extract_recon_team_t50.log
for src in sd14 progan; do
  for kind in pixel latent; do
    python -u src/train_recon.py --kind $kind --source $src --t 50 2>&1 | grep -v -i warn \
      | tee results/logs/recon_${kind}_${src}_team_t50.log
  done
done
python -u src/export_recon_vec.py --t 50 2>&1 | grep -v -i warn | tee results/logs/export_recon_vec.log
