#!/usr/bin/env bash
# =============================================================================
# CS 747 project: download the raw data (GenImage + ProGAN), about 50 GB.
#
# This gives you exactly the same files as everyone else on the team:
# dataset versions are pinned, and topup_train.py picks shards in a fixed order.
#
# Before running:
#   1. conda activate aidet          (needs huggingface_hub and datasets installed)
#   2. Paste your Hugging Face read token below
#      (huggingface.co -> Settings -> Access Tokens -> New token, type "Read")
#   3. Put this file and topup_train.py in the project's src/ folder
#
# Run from anywhere:   bash src/download_data.sh
# If it stops (network drop), just run it again: finished files are skipped
# and partial ones resume.
#
# Result:
#   data/raw/genimage/data/test/<generator>/   official test folders, all 8 generators
#   data/raw/genimage/data/train/<generator>/  extra train shards so each generator
#                                              has >= 10k real + 10k fake
#   data/raw/progan/progan_val/, progan_testset/   8k real + 8k fake
# Next step: python src/prepare_data.py
# =============================================================================
set -e

export HF_TOKEN="hf_YOUR_TOKEN_HERE"   # <-- paste your token here

cd "$(dirname "$0")/.."
RAW=data/raw
GENIMAGE_REV=3f4b9f921a673be09a93b335ed728cea0c6ecf33   # nebula/GenImage-arrow
PROGAN_REV=f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2     # sywang/CNNDetection

if [ "$HF_TOKEN" = "hf_YOUR_TOKEN_HERE" ]; then
  echo "Paste your Hugging Face token into HF_TOKEN at the top of this script first."
  exit 1
fi
command -v hf >/dev/null || { echo "'hf' not found: run 'conda activate aidet' first"; exit 1; }

# 1) GenImage: test folders of all 8 generators (6k real + 6k fake each, ~25 GB)
#    plus the first 13 SD 1.4 train shards (~6 GB)
SD14_TRAIN=""
for i in $(seq -f "%05g" 0 12); do
  SD14_TRAIN="$SD14_TRAIN --include data/train/stable_diffusion_v_1_4/data-$i-of-00189.arrow"
done
hf download nebula/GenImage-arrow --repo-type dataset --revision $GENIMAGE_REV \
  --local-dir $RAW/genimage --include "data/test/*" $SD14_TRAIN --max-workers 8

# 2) ProGAN: val + test zips from CNNDetection (~1.7 GB), then unzip
hf download sywang/CNNDetection progan_val.zip progan_testset.zip \
  --repo-type dataset --revision $PROGAN_REV --local-dir $RAW/progan
for z in progan_val progan_testset; do
  if [ ! -d $RAW/progan/$z ]; then
    python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
      $RAW/progan/$z.zip $RAW/progan/$z
  fi
done

# 3) Top up every generator to >= 10k real + 10k fake with more train shards (~18 GB)
python "$(dirname "$0")/topup_train.py"

echo "DONE. Next: python src/prepare_data.py"
