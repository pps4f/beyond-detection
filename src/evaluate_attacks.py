"""Protocol (iii): white-box and transfer adversarial robustness of the team detectors.

For every crafting model S (--craft, must be differentiable), attack A in {fgsm, pgd} and budget
eps in {2, 4, 8}/255, adversarial images are made on S for the balanced evaluation subset and
scored by every target detector T (--targets). T == S is the white-box result; T != S is a
transfer attack. Clean scores are included as attack "none", eps 0. Adversarial images are
quantised to 8 bits and never written to disk (crafted and scored batch by batch).

Writes/updates results/adversarial.csv:
  crafted_on, attack, eps, detector, model, source, generator, n, accuracy, AP, AUC
(eps in units of 1/255). Rows are upserted, so crafting models can be run separately.

Plan: white-box on A, B, D; transfer from A and B to all others:
  python src/evaluate_attacks.py --craft resnet50_sd14 efficientnet_b0_sd14 clip_linear_sd14 \
      fusion_sd14 --targets all
Runtime grows with crafting models x 33 forward/backward passes per image (FGSM + PGD-10 at
three budgets); crafting on fusion back-propagates through SD 1.5 (~10x slower than CLIP), and
recon/fusion targets run SD on every adversarial batch. Use --per_class to trade off.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from attacks import ATTACKS, quantize
from detectors import available, load_detectors
from eval_common import eval_subset, loader, metric_rows, predict, upsert_csv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "adversarial.csv"
KEYS = ["crafted_on", "attack", "eps", "detector", "generator"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--craft", nargs="+", required=True, help="registry names of models to attack")
    ap.add_argument("--targets", nargs="+", default=["all"], help="registry names, or 'all'")
    ap.add_argument("--attacks", nargs="+", default=list(ATTACKS), choices=list(ATTACKS))
    ap.add_argument("--eps", nargs="+", type=float, default=[2, 4, 8], help="in units of 1/255")
    ap.add_argument("--pgd_steps", type=int, default=10)
    ap.add_argument("--per_class", type=int, default=100, help="images per generator and label")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--sd_craft_batch", type=int, default=4,
                    help="chunk size when crafting on recon/fusion (back-prop through SD 1.5: ~2.5 GB/image)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    targets = available() if args.targets == ["all"] else args.targets
    names = list(dict.fromkeys(args.craft + targets))
    missing = set(names) - set(available(names))
    if missing:
        raise SystemExit(f"files missing for {sorted(missing)} (see configs/detectors.json)")
    dets = load_detectors(names)
    tdets = {n: dets[n] for n in targets}
    for s in args.craft:
        if not dets[s].differentiable:
            raise SystemExit(f"{s} is not differentiable (k-NN); use it only as a target")
    rows = eval_subset(args.per_class)
    print(f"craft on {args.craft}, {len(tdets)} targets, {len(rows)} images", flush=True)

    # clean baseline for every target
    probs = {n: [] for n in tdets}
    for x, _, _ in loader(rows, None, args.batch_size, args.workers):
        for n, p in predict(tdets, x.cuda(non_blocking=True)).items():
            probs[n].append(p)
    clean = metric_rows(tdets, {n: torch.cat(v).numpy() for n, v in probs.items()}, rows,
                        crafted_on="none", attack="none", eps=0.0)
    upsert_csv(clean, args.out, KEYS)

    configs = [(a, e) for a in args.attacks for e in args.eps]
    for s in args.craft:
        t0 = time.time()
        probs = {c: {n: [] for n in tdets} for c in configs}
        for x, y, _ in loader(rows, None, args.batch_size, args.workers):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            for a, e in configs:
                kw = {"steps": args.pgd_steps} if a == "pgd" else {}
                chunk = args.sd_craft_batch if dets[s].kind in ("recon", "fusion") else len(x)
                with torch.enable_grad():
                    xa = torch.cat([quantize(ATTACKS[a](dets[s], x[i:i + chunk], y[i:i + chunk], e / 255, **kw))
                                    for i in range(0, len(x), chunk)])
                for n, p in predict(tdets, xa).items():
                    probs[(a, e)][n].append(p)
        frames = [metric_rows(tdets, {n: torch.cat(v).numpy() for n, v in pr.items()}, rows,
                              crafted_on=s, attack=a, eps=float(e)) for (a, e), pr in probs.items()]
        out = upsert_csv(pd.concat(frames, ignore_index=True), args.out, KEYS)
        wb = out[(out.crafted_on == s) & (out.detector == s)].groupby(["attack", "eps"]).accuracy.mean()
        print(f"crafted on {s}: {time.time() - t0:.0f}s  white-box accuracy "
              + "  ".join(f"{a}@{e:g}: {v:.3f}" for (a, e), v in wb.items()), flush=True)
    print("saved", args.out)


if __name__ == "__main__":
    main()
