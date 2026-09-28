#!/usr/bin/env python3
"""M2 (HANDOFF §3): value-net error vs held-out deep Suisho11 labels.

  PYTHONPATH=/workspace/JHBR5/build python m2_eval.py [--device cuda:0] ckpt.pt [ckpt.pt ...]

Held-out set: /workspace/data/teacher_out/val_value/*.rec (Suisho11 100k-node
scores, not in any training glob). For each checkpoint (v1/v2/v3, arch read
from the checkpoint) reports on the same fixed positions:
  ce_score  cross-entropy vs the teacher score's WDL (lambda = 1: no game-result noise)
  mse_ev    mean squared error of the expected score W + D/2 vs the teacher's
  ce_mix    the training-style target (lambda 0.7) for reference
Lower is better for all three.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, "/workspace/JHBR5/train")
from data import RecordDataset  # noqa: E402
from export import load_checkpoint  # noqa: E402
from model import value_loss, value_target, wdl_from_score  # noqa: E402

ARCH_ID = {"v1": 1, "v2": 2, "v3": 3, "v4": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--shards", default="/workspace/data/teacher_out/val_value/*.rec")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    cache = {}
    for path in args.checkpoints:
        ck, model = load_checkpoint(path)
        arch, fn = ck.get("arch", "v1"), ck.get("stack_fn", 1)
        key = (arch, fn)
        if key not in cache:  # same positions for every net (fixed seed, no loop)
            ds = RecordDataset([args.shards], args.batch_size, args.batch_size, 777, loop=False,
                               arch=ARCH_ID[arch], stack_fn=fn)
            cache[key] = [b for _, b in zip(range(args.batches), ds)]
        model.to(dev).eval()
        tot = {"ce_score": 0.0, "mse_ev": 0.0, "ce_mix": 0.0}
        n_tot = 0
        with torch.no_grad():
            for b in cache[key]:
                b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
                z = model(b)
                n = b["n"]
                t1 = wdl_from_score(b["score"])
                p = torch.softmax(z, dim=1)
                tot["ce_score"] += value_loss(z, t1).item() * n
                tot["mse_ev"] += ((p[:, 0] + 0.5 * p[:, 1] - t1[:, 0] - 0.5 * t1[:, 1]) ** 2).mean().item() * n
                tot["ce_mix"] += value_loss(z, value_target(b, 0.7, 340.0, 270.0)).item() * n
                n_tot += n
        print(f"{path}  arch={arch} stack_fn={ck.get('stack_fn', '-')} step={ck.get('step')} n={n_tot}  "
              + "  ".join(f"{k} {v / n_tot:.5f}" for k, v in tot.items()), flush=True)
        model.cpu()


if __name__ == "__main__":
    main()
