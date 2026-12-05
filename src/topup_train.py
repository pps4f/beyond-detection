"""CS 747 project: top up each GenImage generator to at least 10k real + 10k fake.

The official GenImage test folders only have 6k real + 6k fake per generator.
This script downloads that generator's train shards one at a time, in a fixed
order, until both classes reach 10k. Everyone who runs it gets the same shards.

Normally download_data.sh calls this for you. To run it on its own:
    conda activate aidet
    python src/topup_train.py
Safe to re-run: shards already on disk are not downloaded again.
"""
import os
import subprocess
from pathlib import Path

from datasets import Dataset
from huggingface_hub import HfApi

import os
from dotenv import load_dotenv

load_dotenv() # Reads the .env file

HF_TOKEN = os.getenv("HF_TOKEN")


# Paste your Hugging Face read token here (or set HF_TOKEN in your environment;
# download_data.sh already does that).
# HF_TOKEN = os.environ.get("HF_TOKEN", "hf_YOUR_TOKEN_HERE")

REPO = "nebula/GenImage-arrow"
REVISION = "3f4b9f921a673be09a93b335ed728cea0c6ecf33"  # same pin as download_data.sh
RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "genimage"
GENERATORS = ["stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "Midjourney",
              "ADM", "glide", "wukong", "VQDM", "BigGAN"]
TARGET = 10_000  # per class


def label_counts(files):
    real = fake = 0
    for f in files:
        labels = Dataset.from_file(str(f))["label"]  # 0 real, 1 fake
        fake += sum(labels)
        real += len(labels) - sum(labels)
    return real, fake


def main():
    if HF_TOKEN == "hf_YOUR_TOKEN_HERE":
        raise SystemExit("Paste your Hugging Face token into HF_TOKEN at the top of this script.")
    env = {**os.environ, "HF_TOKEN": HF_TOKEN}

    remote = sorted(f for f in HfApi(token=HF_TOKEN).list_repo_files(
                        REPO, repo_type="dataset", revision=REVISION)
                    if f.startswith("data/train/") and f.endswith(".arrow"))
    for g in GENERATORS:
        shards = [f for f in remote if f.split("/")[2] == g]

        def local():
            return sorted((RAW / "data/test" / g).glob("*.arrow")) + \
                sorted((RAW / "data/train" / g).glob("*.arrow"))

        real, fake = label_counts(local())
        i = 0
        while min(real, fake) < TARGET:
            if not (RAW / shards[i]).exists():
                subprocess.run(["hf", "download", REPO, shards[i], "--repo-type", "dataset",
                                "--revision", REVISION, "--local-dir", str(RAW)],
                               check=True, env=env)
            i += 1
            real, fake = label_counts(local())
        print(f"{g}: {real} real, {fake} fake, {i} train shards", flush=True)


if __name__ == "__main__":
    main()
