"""Shared detector zoo for the evaluation protocols (robustness, attacks, Grad-CAM).

Every team model is wrapped with the team interface:
    0-1 RGB image tensor [B, 3, 256, 256]  ->  fake logit [B]
and carries .name, .model, .source, .kind, .differentiable. Preprocessing (crop, resize,
normalisation, CLIP encoding, SD reconstruction) happens inside the wrapper, so perturbations
and adversarial noise are always applied to the image itself.

Models are listed in configs/detectors.json (name -> spec); each person edits only their entries.
Kinds and their spec fields:
  cnn          arch (resnet50 | efficientnet_b0), checkpoint            Person 1
               checkpoint = {"model_state_dict": ...} (train_cnn.py) or a plain state dict
  clip_linear  checkpoint: pickled sklearn LogisticRegression (or Pipeline with StandardScaler),
               or torch {"weight": [768], "bias": []}; clip_arch, clip_pretrained   Person 2
  clip_knn     k, features (.npy of cached CLIP embeddings), index (CSV with the same row order:
               path,label,generator,split; or only path plus "splits": split CSV to merge),
               or checkpoint = pickled sklearn KNeighborsClassifier
  recon        checkpoint from train_recon.py (pixel or latent)                     Person 3
  fusion       checkpoint, recon (name of the recon entry trained on the same source)  Person 2
               checkpoint = {"state_dict": MLP state, "inputs": ["clip", "recon"], "hidden": 256,
                             optional "mean"/"std" over the concatenated input}
               MLP = Sequential(Linear(d, hidden), ReLU(), Linear(hidden, 1)), d = 768 and/or 512;
               or {"module": <whole nn.Module>} for any other head. CLIP part = L2-normalised
               768-d embedding; recon part = 512-d pooled ResNet-18 feature (export_recon_vec.py).
Usage:
  from detectors import load_detectors
  dets = load_detectors(["resnet50_sd14", "recon_sd14"])   # dict name -> module on cuda, eval
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "configs" / "detectors.json"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Memo(nn.Module):
    """Shares one backbone between detectors: without grad, the same input tensor object is
    only processed once (e.g. CLIP for probe + k-NN + fusion, SD for both recon models)."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self._key, self._out = None, None

    def forward(self, x):
        if torch.is_grad_enabled():
            return self.module(x)
        if self._key is not None and self._key[0] is x and self._key[1] == x._version:
            return self._out
        out = self.module(x)
        self._key, self._out = (x, x._version), out  # holding x keeps its identity unique
        return out


class Detector(nn.Module):
    differentiable = True

    def __init__(self, name, spec):
        super().__init__()
        self.name, self.kind = name, spec["kind"]
        self.model = spec.get("model", name)
        self.source = spec.get("source", "")


def _normalize(x, mean, std):
    return (x - x.new_tensor(mean).view(1, 3, 1, 1)) / x.new_tensor(std).view(1, 3, 1, 1)


# ---------------------------------------------------------------- A: CNNs (Person 1)
def build_cnn(arch):
    if arch == "resnet50":
        import torchvision
        m = torchvision.models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m, m.layer4
    if arch == "efficientnet_b0":
        import timm
        m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
        return m, m.conv_head
    raise ValueError(arch)


class CNNDetector(Detector):
    """Team eval transform: centre crop 224, ImageNet normalisation."""

    def __init__(self, name, spec):
        super().__init__(name, spec)
        self.net, self.target_layer = build_cnn(spec["arch"])
        state = torch.load(ROOT / spec["checkpoint"], map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            state = state.get("model_state_dict", state.get("model", state))
        self.net.load_state_dict(state)

    def forward(self, x):
        return self.net(_normalize(TF.center_crop(x, 224), IMAGENET_MEAN, IMAGENET_STD)).view(-1)


# ---------------------------------------------------------------- B: CLIP (Person 2)
class ClipEncoder(nn.Module):
    """Frozen OpenCLIP image encoder -> L2-normalised embedding (Resize 224 bicubic, CLIP norm).
    Exact OpenCLIP PIL preprocessing without grad; a differentiable equivalent with grad."""

    def __init__(self, arch="ViT-L-14-quickgelu", pretrained="openai"):
        super().__init__()
        import open_clip
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.clip = self.clip.visual
        self.mean, self.std = open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD

    def forward(self, x):
        if not torch.is_grad_enabled():
            # scoring: inputs are 8-bit images (clean, perturbed or quantised adversarial), so use
            # OpenCLIP's own PIL preprocessing; this reproduces the cached features exactly
            from PIL import Image
            imgs = (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            x = torch.stack([self.preprocess(Image.fromarray(i)) for i in imgs]).to(x.device)
            return F.normalize(self.clip(x).float(), dim=-1)
        # crafting attacks: differentiable approximation of the same preprocessing
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        # PIL (OpenCLIP's preprocessing) rounds the resized image to uint8; without this the
        # embeddings drift (cosine 0.97 on some images). Straight-through so attacks still work.
        x = x + ((x.clamp(0, 1) * 255).round() / 255 - x).detach()
        return F.normalize(self.clip(_normalize(x, self.mean, self.std)).float(), dim=-1)


class ClipLinearDetector(Detector):
    def __init__(self, name, spec, encoder):
        super().__init__(name, spec)
        self.encoder = encoder
        obj = _load_any(ROOT / spec["checkpoint"])
        mean = scale = None
        if hasattr(obj, "steps"):  # sklearn Pipeline(scaler, clf)
            scaler, obj = obj.steps[0][1], obj.steps[-1][1]
            mean, scale = scaler.mean_, scaler.scale_
        if hasattr(obj, "coef_"):
            w, b = obj.coef_.reshape(-1), obj.intercept_.reshape(-1)
        else:
            w, b = np.asarray(obj["weight"]).reshape(-1), np.asarray(obj["bias"]).reshape(-1)
        d = len(w)
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(b, dtype=torch.float32))
        self.register_buffer("mu", torch.tensor(mean if mean is not None else np.zeros(d), dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(scale if scale is not None else np.ones(d), dtype=torch.float32))

    def forward(self, x):
        return ((self.encoder(x) - self.mu) / self.sd) @ self.w + self.b


class ClipKNNDetector(Detector):
    """k-NN with cosine similarity on the source's training embeddings; logit of the fake fraction."""
    differentiable = False

    def __init__(self, name, spec, encoder):
        super().__init__(name, spec)
        self.encoder, self.k = encoder, int(spec.get("k", 5))
        if "checkpoint" in spec:
            knn = _load_any(ROOT / spec["checkpoint"])
            X, y = knn._fit_X, np.asarray(knn.classes_)[knn._y]
            self.k = knn.n_neighbors
        else:
            X = np.load(ROOT / spec["features"], mmap_mode="r")
            idx = pd.read_csv(ROOT / spec["index"])
            if "split" not in idx:  # index lists only paths: take labels/splits from the split file
                idx = idx.merge(pd.read_csv(ROOT / spec["splits"]), on="path", how="left")
            if len(idx) != len(X):
                raise ValueError(f"{name}: {len(idx)} index rows vs {len(X)} features")
            rows = np.flatnonzero(((idx.split == "train") & (idx.generator == spec["source"])).values)
            X, y = np.asarray(X[rows], dtype=np.float32), idx.label.values[rows]
        X = F.normalize(torch.tensor(np.asarray(X), dtype=torch.float32), dim=-1)
        self.register_buffer("train_x", X)
        self.register_buffer("train_y", torch.tensor(y, dtype=torch.float32))

    def forward(self, x):
        sims = self.encoder(x) @ self.train_x.T
        p = self.train_y[sims.topk(self.k, dim=1).indices].mean(1)
        p = p.clamp(0.5 / self.k, 1 - 0.5 / self.k)
        return torch.log(p) - torch.log1p(-p)


# ---------------------------------------------------------------- C: reconstruction (Person 3)
class ReconWrapper(Detector):
    def __init__(self, name, spec, pipeline):
        super().__init__(name, spec)
        from recon_model import ReconDetector
        self.rd = ReconDetector(ROOT / spec["checkpoint"], pipeline=pipeline)

    def error_map(self, x):
        latent, pixel = self.rd.pipeline(x)
        err = pixel if self.rd.kind == "pixel" else latent
        return (err - self.rd.mean) / self.rd.std

    def features(self, x):
        """512-d pooled trunk feature and logit (pixel ResNet-18), as in export_recon_vec.py."""
        net = self.rd.classifier
        f = nn.Sequential(*list(net.children())[:-1])(self.error_map(x)).flatten(1)
        return f, net.fc(f).view(-1)

    def forward(self, x):
        return self.rd.classifier(self.error_map(x)).view(-1)


# ---------------------------------------------------------------- D: fusion (Person 2)
class FusionDetector(Detector):
    def __init__(self, name, spec, encoder, recon):
        super().__init__(name, spec)
        self.encoder, self.recon = encoder, recon
        state = torch.load(ROOT / spec["checkpoint"], map_location="cpu", weights_only=False)
        self.inputs = state.get("inputs", ["clip", "recon"])
        if "module" in state:
            self.head = state["module"]
        else:
            d = 768 * ("clip" in self.inputs) + 512 * ("recon" in self.inputs)
            self.head = nn.Sequential(nn.Linear(d, state.get("hidden", 256)), nn.ReLU(),
                                      nn.Linear(state.get("hidden", 256), 1))
            self.head.load_state_dict(state["state_dict"])
        self.register_buffer("mu", torch.as_tensor(state["mean"]).float() if "mean" in state else None)
        self.register_buffer("sd", torch.as_tensor(state["std"]).float() if "std" in state else None)

    def forward(self, x):
        parts = []
        if "clip" in self.inputs:
            parts.append(self.encoder(x))
        if "recon" in self.inputs:
            parts.append(self.recon.features(x)[0].float())
        z = torch.cat(parts, 1)
        if self.mu is not None:
            z = (z - self.mu) / self.sd
        return self.head(z).view(-1)


# ---------------------------------------------------------------- loading
def _load_any(path):
    if Path(path).suffix in (".pkl", ".pickle", ".joblib"):
        try:
            import joblib
            return joblib.load(path)
        except Exception:
            with open(path, "rb") as f:
                return pickle.load(f)
    return torch.load(path, map_location="cpu", weights_only=False)


def registry():
    return {k: v for k, v in json.loads(REGISTRY.read_text()).items() if not k.startswith("_")}


def available(names=None):
    """Registry entries whose files exist (all entries if names is None)."""
    reg = registry()
    names = names or list(reg)
    out = []
    for n in names:
        spec = reg[n]
        files = [spec[k] for k in ("checkpoint", "features", "index") if k in spec]
        if all((ROOT / f).exists() for f in files):
            out.append(n)
    return out


def load_detectors(names, device="cuda"):
    """name -> detector module (eval, no parameter grads). Backbones are shared via Memo."""
    reg = registry()
    shared, dets = {}, {}

    def clip_encoder(spec):
        key = ("clip", spec.get("clip_arch", "ViT-L-14-quickgelu"), spec.get("clip_pretrained", "openai"))
        if key not in shared:
            shared[key] = Memo(ClipEncoder(key[1], key[2]))
        return shared[key]

    def recon_pipeline(t):
        if ("sd", t) not in shared:
            from recon_model import ReconErrorPipeline
            shared[("sd", t)] = Memo(ReconErrorPipeline(t=t))
        return shared[("sd", t)]

    def build(name):
        if name in dets:
            return dets[name]
        if name not in reg:
            raise KeyError(f"{name} not in {REGISTRY}")
        spec = reg[name]
        kind = spec["kind"]
        if kind == "cnn":
            d = CNNDetector(name, spec)
        elif kind == "clip_linear":
            d = ClipLinearDetector(name, spec, clip_encoder(spec))
        elif kind == "clip_knn":
            d = ClipKNNDetector(name, spec, clip_encoder(spec))
        elif kind == "recon":
            t = torch.load(ROOT / spec["checkpoint"], map_location="cpu")["t"]
            d = ReconWrapper(name, spec, recon_pipeline(t))
        elif kind == "fusion":
            d = FusionDetector(name, spec, clip_encoder(spec), build(spec["recon"]))
        else:
            raise ValueError(f"{name}: unknown kind {kind}")
        dets[name] = d.to(device).eval().requires_grad_(False)
        return dets[name]

    for n in names:
        build(n)
    return {n: dets[n] for n in names}
