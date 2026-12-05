"""Person 3: single-step SD 1.5 reconstruction error (LaRE-style) and the recon detectors.

ReconErrorPipeline: 0-1 image [B,3,256,256] -> latent error [B,4,32,32], pixel error [B,3,256,256]
  z0     = vae.encode(x).latent_dist.mean * 0.18215
  zt     = scheduler.add_noise(z0, noise, t)
  eps    = unet(zt, t, empty prompt)
  z0_hat = (zt - sqrt(1 - a_t) * eps) / sqrt(a_t)
  latent error = |z0 - z0_hat|, pixel error = |x - vae.decode(z0_hat / 0.18215)|  (x in 0-1)

ReconDetector: the team model interface (0-1 image in, one logit out) = frozen pipeline + trained
classifier on the error map. Used for robustness, transfer attacks and Grad-CAM.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parent.parent
SD15 = ROOT / "checkpoints" / "sd15"  # fp16 diffusers weights, see README
VAE_SCALE = 0.18215

# team: the shared split (data/splits.csv), the one every track reports on.
SPLIT_SETS = {
    "team": dict(csv="data/splits.csv", sub="", sources={"sd14": "stable_diffusion_v_1_4", "progan": "ProGAN"}),
}


def split_paths(split_set, t):
    """Where one split set's recon features, checkpoints, scores and results go."""
    s = SPLIT_SETS[split_set]
    return dict(csv=ROOT / s["csv"], sources=s["sources"],
                features=ROOT / "features" / "recon" / s["sub"] / f"t{t}",
                checkpoints=ROOT / "checkpoints" / s["sub"],
                scores=ROOT / "results" / "scores" / s["sub"],
                results=ROOT / "results" / s["sub"] / "recon_crossgen.csv")


class ReconErrorPipeline(nn.Module):
    def __init__(self, t=50, seed=0, sd_path=SD15):
        super().__init__()
        # VAE in fp32: the SD 1.x VAE can overflow in fp16; UNet in fp16 for speed
        self.vae = AutoencoderKL.from_pretrained(sd_path, subfolder="vae", variant="fp16",
                                                 torch_dtype=torch.float32)
        self.unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet", variant="fp16",
                                                         torch_dtype=torch.float16)
        self.scheduler = DDPMScheduler.from_pretrained(sd_path, subfolder="scheduler")
        tok = CLIPTokenizer.from_pretrained(sd_path, subfolder="tokenizer")
        text = CLIPTextModel.from_pretrained(sd_path, subfolder="text_encoder", variant="fp16",
                                             torch_dtype=torch.float16)
        ids = tok([""], padding="max_length", max_length=tok.model_max_length,
                  return_tensors="pt").input_ids
        with torch.no_grad():
            self.register_buffer("empty_prompt", text(ids)[0], persistent=False)
        self.t, self.seed = t, seed
        self.requires_grad_(False).eval()

    def forward(self, x, noise=None):
        """x: 0-1 images [B,3,H,W]. Returns (latent_err, pixel_err), both float32."""
        b = x.shape[0]
        z0 = self.vae.encode(x.float() * 2 - 1).latent_dist.mean * VAE_SCALE
        if noise is None:  # one fixed noise sample shared by every image: same treatment for real
            # and fake, and the error map does not depend on batch size or order
            noise = torch.randn((1, *z0.shape[1:]), device=z0.device,
                                generator=torch.Generator(z0.device).manual_seed(self.seed)).expand_as(z0)
        t = torch.full((b,), self.t, device=x.device, dtype=torch.long)
        zt = self.scheduler.add_noise(z0, noise, t)
        eps = self.unet(zt.half(), t, encoder_hidden_states=self.empty_prompt.expand(b, -1, -1)).sample
        a_t = self.scheduler.alphas_cumprod.to(x.device)[self.t]
        z0_hat = (zt - (1 - a_t).sqrt() * eps.float()) / a_t.sqrt()
        x_hat = (self.vae.decode(z0_hat / VAE_SCALE).sample.clamp(-1, 1) + 1) / 2
        return (z0 - z0_hat).abs(), (x.float() - x_hat).abs()


def pixel_classifier():
    """ResNet-18 from scratch on 3x256x256 pixel error maps."""
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def latent_classifier():
    """Tiny 4-layer CNN on 4x32x32 latent error maps."""
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(block(4, 32), block(32, 64), nn.MaxPool2d(2), block(64, 128), nn.MaxPool2d(2),
                         block(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 1))


class ReconDetector(nn.Module):
    """Team interface: 0-1 image [B,3,256,256] -> logit [B]."""

    def __init__(self, ckpt, pipeline=None):
        super().__init__()
        state = torch.load(ckpt, map_location="cpu")
        self.kind = state["kind"]  # "pixel" or "latent"
        self.pipeline = pipeline or ReconErrorPipeline(t=state["t"])
        self.classifier = pixel_classifier() if self.kind == "pixel" else latent_classifier()
        self.classifier.load_state_dict(state["model"])
        self.register_buffer("mean", state["mean"])
        self.register_buffer("std", state["std"])

    def forward(self, x):
        latent_err, pixel_err = self.pipeline(x)
        err = pixel_err if self.kind == "pixel" else latent_err
        return self.classifier((err - self.mean) / self.std).view(-1)
