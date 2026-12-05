# Beyond Detection: Cross-Generator Detection of AI-Generated Images

This project trains image detectors to distinguish real images from AI-generated images and evaluates how well they generalize to generators they were not trained on. It includes ResNet-50 and EfficientNet-B0 baselines, plus CLIP and diffusion reconstruction tracks and robustness evaluations.

Labels use `0 = real` and `1 = fake`; split names are `train`, `val`, and `test`.

## Workflow

1. Download GenImage and ProGAN data.
2. Standardize available images and create deterministic splits.
3. Train detectors and evaluate them across generators.
4. Optionally run robustness, adversarial, and Grad-CAM evaluations.

Raw datasets, processed images, checkpoints, and feature caches are large and are kept out of Git. The download script estimates roughly 50 GB; preparation and model tracks need additional storage and compute.

## Setup and data

Install the dependencies in `requirements.txt` in a Python environment with PyTorch support. Some optional tracks need extra packages: `datasets` and `huggingface_hub` for GenImage preparation/download, `open_clip_torch` for CLIP, and `diffusers`/`transformers` for reconstruction models. The download script requires the Hugging Face `hf` CLI and a read token in `HF_TOKEN`.

```bash
export HF_TOKEN="your_read_token"
bash src/download_data.sh
python src/prepare_data.py
```

The download script calls `src/topup_train.py` itself. Note: `src/download_data.sh` currently assigns a placeholder to `HF_TOKEN`, overriding an exported token; remove that assignment locally to use the environment variable. Never commit a token.

Preparation reads available raw data from `data/raw/genimage/` and `data/raw/progan/`, writes standardized 256×256 RGB images under `data/processed/`, and creates `data/splits.csv`. Splits are stratified by generator and label at 80/10/10, with seed 747. The table records paths, labels, generators, and splits. The repository may not contain the raw or processed files.

GenImage includes test data for ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion 1.4 and 1.5, VQDM, and Wukong. ProGAN provides real/fake images organized by category and serves as a GAN training source. Data sources and papers:

- GenImage: [paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf), [dataset](https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS)
- CNNDetection / ProGAN: [paper](https://arxiv.org/abs/1912.11035), [dataset repository](https://github.com/PeterWang512/CNNDetection/tree/master/dataset), [ProGAN archive](https://cmu.app.box.com/s/4syr4womrggfin0tsfhxohaec5dh6n48)

## CNN training and evaluation

By default, training uses Stable Diffusion 1.4 and ProGAN as sources and trains ResNet-50 and EfficientNet-B0 for 10 epochs. It saves each best-validation-AP checkpoint as `results/checkpoints/{architecture}_{source}.pt` and evaluates it across available generators into `results/cnn_crossgen.csv`.

```bash
python src/train_cnn.py
python src/train_cnn.py --sources ProGAN --architectures resnet50 --epochs 5
```

Training does not currently resume from checkpoints. Use `--no-evaluate` to train without the automatic evaluation step. To evaluate a checkpoint separately:

```bash
python src/evaluate.py \
  --checkpoint results/checkpoints/resnet50_ProGAN.pt \
  --architecture resnet50 --source ProGAN \
  --generator ADM --output results/cnn_crossgen.csv
```

Evaluation reports accuracy, average precision (AP), and ROC AUC. Each evaluated generator must have both labels. See `python src/train_cnn.py --help`, `python src/prepare_data.py --help`, and `python src/evaluate.py --help` for options.

## Additional model tracks

### CLIP features

`src/extract_clip.py` caches normalized CLIP image features in CSV row order. It requires `open_clip_torch`; its first run may download pretrained weights.

```bash
python src/extract_clip.py --batch-size 16 --num-workers 0
```

The cached ViT-L/14 embeddings also support the linear-probe and 5-NN results. The probe
training/evaluation code is shared with the backbone comparison below; detector entries in
`configs/detectors.json` describe the expected checkpoints and feature cache.

### Reproducing the PDF experiments

The report's experiments map to these scripts. Run them from the repository root, after
preparing `data/splits.csv` and creating the required model checkpoints and feature caches.

| PDF experiment | Script / command | Protocol details |
| --- | --- | --- |
| Cross-generator CNN results (A) | `python src/train_cnn.py` | ResNet-50 and EfficientNet-B0, sources SD 1.4 and ProGAN, 10 epochs; evaluates all available generators. |
| CLIP linear probe and k-NN (B) | `python src/extract_clip.py`; then use the CLIP probe/evaluation code in `src/clip_backbone_ablation.py evaluate` | OpenAI ViT-L/14, normalized embeddings; logistic regression `C=1`, `max_iter=1000`; k-NN uses `k=5`. The backbone script also refits the L/14 probe. |
| Reconstruction pixel/latent detectors (C) and fusion / single-signal MLPs (D) | `bash src/run_recon.sh`; fusion MLP training is in `src/person2_next_steps.py` (`train` stage, after its `setup`) | SD 1.5 single-step reconstruction at `t=50`; train on SD 1.4 or ProGAN. |
| Timestep ablation | `bash src/run_ablation_t.sh 20 100` | Runs `t=20` and `t=100`; `t=50` is the main run from `bash src/run_recon.sh`. |
| CLIP backbone ablation | `python src/clip_backbone_ablation.py extract`; `python src/clip_backbone_ablation.py evaluate` | Compares OpenAI ViT-B/32 and ViT-L/14 linear probes for both training sources on the full test split. This changes both model size and patch size. |
| Post-processing robustness (ii) | `python src/robustness.py --models <registry names>` | Defaults to 250 real and 250 fake images per generator (hash-ranked subset), clean plus JPEG q=90/70/50, downscale to 128 and back, blur sigma=1/2. No retraining. |
| Adversarial robustness (iii) | `python src/evaluate_attacks.py --craft <registry names> --targets <registry names> --per_class 100` | Defaults to FGSM and PGD-10, epsilon 2/4/8 over 255, quantized 8-bit adversarial inputs. Use 100/class for CNN attacks; use `--per_class 25` for CLIP, reconstruction, and fusion attacks to match the report. k-NN is target-only. |
| Grad-CAM (iv) | `python src/gradcam.py --models <CNN and reconstruction registry names>` | CNN last convolutional stage and reconstruction classifier on error maps. |
| Table V mean reconstruction error | `python src/extract_recon.py --t 50`; then `python src/analyze_recon_error.py --t 50 --per-class 300` | Selects 300 real and 300 fake test images per generator using a deterministic path hash; reports mean absolute pixel error multiplied by 255. |

For example, run the robustness conditions on the two SD 1.4 trained families with
`python src/robustness.py --models resnet50_sd14 clip_linear_sd14 recon_sd14 fusion_sd14`.
To run attacks with the report's smaller CLIP/reconstruction/fusion subset, pass the matching
craft and target registry names and set `--per_class 25`; for the CNN subset, use `100`.
The full convenience runner `bash src/run_evaluations.sh` runs robustness, attacks, Grad-CAM,
and plotting for registry entries whose artifacts are available. It uses 100/class for attacks,
so it does not by itself match the report's 25/class subset for B–D.

#### Required artifacts and limitations

Large datasets, processed images, CLIP features, reconstruction maps, and trained checkpoints
are generated locally and are not included in Git. `configs/detectors.json` lists checkpoint
and feature paths; `python src/robustness.py --models ...` and the attack/Grad-CAM tools report
which files are missing. Reconstruction extraction expects Stable Diffusion 1.5 weights under
`checkpoints/sd15/` (see `src/recon_model.py`). The fusion workflow in
`src/person2_next_steps.py` also expects the evaluation and reconstruction feature ZIP archives
described in that script; those archives are not tracked here.

The PDF cites pinned Hugging Face dataset and model revisions. Before attempting exact
reproduction, verify that the download/preparation scripts use those same revisions; changing
upstream revisions can change the image set. Results also depend on the report's single training
seed and installed package versions. The adversarial gradients for CLIP use an approximation
through image preprocessing, as described in the report and attack code.

### Diffusion reconstruction detectors

The reconstruction workflow extracts error maps, trains pixel and latent detectors on Stable Diffusion 1.4 and ProGAN, and exports reconstruction features for fusion models. It requires the optional diffusion dependencies and the model checkpoint files described in the scripts.

```bash
bash src/run_recon.sh
bash src/run_ablation_t.sh 20 100
```

### Robustness, attacks, and visualizations

`configs/detectors.json` lists detector configurations and expected checkpoint/feature paths. Entries with missing files are skipped by the full evaluation runner.

```bash
bash src/run_evaluations.sh
python src/robustness.py --models resnet50_sd14
python src/evaluate_attacks.py --craft resnet50_sd14 --targets all
python src/gradcam.py --models resnet50_sd14
python src/plot_evaluations.py
```

These runs can be time- and GPU-intensive. Results are written under `results/`, including robustness and adversarial CSVs and plots. Use each script's `--help` for selection and runtime options. Model-specific checkpoint formats and feature alignment requirements are documented in `src/detectors.py` and the corresponding extraction/training scripts.

## Repository map

- `src/download_data.sh`, `src/topup_train.py`: download datasets and top up training shards.
- `src/prepare_data.py`: standardize source images and create split metadata.
- `src/dataset.py`, `src/models.py`, `src/metrics.py`: shared data, model, and metric helpers.
- `src/train_cnn.py`, `src/evaluate.py`: CNN baseline training and evaluation.
- `src/extract_clip.py`, `src/recon_model.py`, `src/train_recon.py`: optional model tracks.
- `src/robustness.py`, `src/evaluate_attacks.py`, `src/gradcam.py`: extended evaluations.
