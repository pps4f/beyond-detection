"""White-box L-inf attacks on any differentiable team detector (0-1 image -> fake logit).

Untargeted: each image is pushed away from its true label (fakes towards "real", reals towards
"fake") by ascending the binary cross-entropy. eps and alpha are in 0-1 pixel units (8/255 etc.),
applied to the image itself, so the detector's own preprocessing (crop, CLIP resize, SD
reconstruction) is part of the attacked function.

  fgsm(model, x, y, eps)
  pgd(model, x, y, eps, steps=10, alpha=2.5*eps/steps, random_start=True)
  quantize(x): round to 8-bit levels, as a saved PNG would be (stays within eps for eps = k/255)
"""
import torch
import torch.nn.functional as F


def _grad(model, x, y):
    x = x.detach().requires_grad_(True)
    loss = F.binary_cross_entropy_with_logits(model(x).float().view(-1), y.float(), reduction="sum")
    return torch.autograd.grad(loss, x)[0]


def fgsm(model, x, y, eps):
    return (x + eps * _grad(model, x, y).sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps=10, alpha=None, random_start=True, seed=0):
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    x0 = x.detach()
    xa = x0
    if random_start:
        g = torch.Generator(device=x.device).manual_seed(seed)
        xa = (x0 + (torch.rand(x0.shape, generator=g, device=x.device) * 2 - 1) * eps).clamp(0, 1)
    for _ in range(steps):
        xa = xa + alpha * _grad(model, xa, y).sign()
        xa = torch.min(torch.max(xa, x0 - eps), x0 + eps).clamp(0, 1).detach()
    return xa


def quantize(x):
    return (x * 255).round() / 255


ATTACKS = {"fgsm": fgsm, "pgd": pgd}
