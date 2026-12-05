#!/usr/bin/env bash
# Protocols (ii)-(iv) for every detector in configs/detectors.json whose files exist.
# Each step upserts its CSV, so people can also run only their own detectors (--models ...).
set -e
cd "$(dirname "$0")/.."
mkdir -p results/logs
TEAM="resnet50_sd14 resnet50_progan efficientnet_b0_sd14 efficientnet_b0_progan clip_linear_sd14 clip_linear_progan clip_knn_sd14 clip_knn_progan recon_sd14 recon_progan fusion_sd14 fusion_progan"
AVAILABLE=$(python -c "import sys; sys.path.insert(0,'src'); from detectors import available; print(' '.join(available('$TEAM'.split())))")
echo "detectors: $AVAILABLE"
# (ii) post-processing robustness, 4,500 images x 7 conditions
python -u src/robustness.py --models $AVAILABLE 2>&1 | grep -v -i warn | tee results/logs/robustness.log
# (iii) white-box on A, B, D; transfer from A and B to every detector (1,800 images)
CRAFT=$(python -c "import sys; sys.path.insert(0,'src'); from detectors import available; print(' '.join(available('resnet50_sd14 efficientnet_b0_sd14 clip_linear_sd14 resnet50_progan efficientnet_b0_progan clip_linear_progan fusion_sd14 fusion_progan'.split())))")
python -u src/evaluate_attacks.py --craft $CRAFT --targets $AVAILABLE 2>&1 | grep -v -i warn | tee results/logs/adversarial.log
# (iv) Grad-CAM on A and C
GC=$(python -c "import sys; sys.path.insert(0,'src'); from detectors import available; print(' '.join(available('resnet50_sd14 resnet50_progan recon_sd14 recon_progan'.split())))")
python -u src/gradcam.py --models $GC 2>&1 | grep -v -i warn | tee results/logs/gradcam.log
python src/plot_evaluations.py
