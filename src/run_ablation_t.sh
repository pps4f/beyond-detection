#!/usr/bin/env bash
# Protocol (iv) ablation: reconstruction timestep t for detector C (team split).
# Each t: extract error maps (~70 min, ~32 GB in features/recon/t<t>/), then train the pixel
# ResNet-18 on SD 1.4 and on ProGAN. Results are added to results/recon_crossgen.csv with model
# name recon_resnet18_pixel_t<t>. t=50 is the main run. Usage: bash src/run_ablation_t.sh 20 100
set -e
cd "$(dirname "$0")/.."
mkdir -p results/logs
for t in ${@:-20 100}; do
  python -u src/extract_recon.py --t $t 2>&1 | grep -v -i warn | tee results/logs/extract_recon_team_t$t.log
  for src in sd14 progan; do
    python -u src/train_recon.py --kind pixel --source $src --t $t 2>&1 | grep -v -i warn \
      | tee results/logs/recon_pixel_${src}_team_t$t.log
  done
done
