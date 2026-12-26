#!/usr/bin/env python3
"""JHBR5 trainer for the value and policy networks.

  python train/train.py --net value  --shards data/*.rec --l1 1024 --steps 200000 --out runs/v1
  python train/train.py --net policy --shards data/*.rec --l1 4096 --steps 200000 --out runs/p1

Checkpoints (`ckpt_<step>.pt`, `ckpt_last.pt`) contain the float weights;
`export.py` (or `--export`) produces the engine's .nn file.
"""
import argparse
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jhbr5  # noqa: E402
from data import RecordDataset  # noqa: E402
from export import export_policy, export_value, DEFAULT_CALIB  # noqa: E402
from model import FS7SpatialValueNet, PolicyNet, ValueNet, mlh_loss, policy_loss, value_loss, value_target  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=["value", "policy"], required=True)
    ap.add_argument("--shards", nargs="+", required=True, help="shard files, globs or directories")
    ap.add_argument("--l1", type=int, default=None, help="value: 1024, policy: 4096")
    ap.add_argument("--l2", type=int, default=None, help="value: L2 hidden size (default 32 legacy / 256 FS6, max 512)")
    ap.add_argument("--l3", type=int, default=None, help="value: L3 hidden size for legacy float trunk (default 64, max 128)")
    ap.add_argument("--int8-trunk", action="store_true", help="value: use FS6 batched INT8 residual trunk")
    ap.add_argument("--res-blocks", type=int, default=2, help="value (FS6): number of 2-layer INT8 residual blocks (0..4)")
    ap.add_argument("--spatial-trunk", action="store_true", help="value: use FS7 81-square INT8 Spatial Token-Mixer trunk")
    ap.add_argument("--sp-channels", type=int, default=48, help="value (FS7): spatial mixer channel width C (multiple of 16)")
    ap.add_argument("--sp-blocks", type=int, default=3, help="value (FS7): number of spatial mixer blocks (1..4)")
    ap.add_argument("--fuse-h", type=int, default=128, help="value (FS7): fusion hidden width (multiple of 16)")
    ap.add_argument("--use-l2-skip", action="store_true", help="value: enable L2->L4 residual skip connection")
    ap.add_argument("--policy-h1", type=int, default=0, help="policy (MB4): 2-layer INT8 trunk H1 width (e.g. 512; 0 = legacy 1-layer)")
    ap.add_argument("--policy-h2", type=int, default=0, help="policy (MB4): 2-layer INT8 trunk H2 width (e.g. 256; 0 = legacy 1-layer)")
    ap.add_argument("--use-move-feats", action="store_true", help="policy (MB4): enable 24-bit per-move tactical feature head")
    ap.add_argument("--no-qat", action="store_true", help="FS6/MB4: disable straight-through fake quantization during training")
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--schedule", choices=["exp", "cosine", "flat-cosine"], default="flat-cosine",
                    help="lr after warmup: exponential decay to lr-final, cosine to lr-final, or flat then cosine")
    ap.add_argument("--flat-frac", type=float, default=0.6, help="flat-cosine: fraction of steps at the peak lr")
    ap.add_argument("--val-shards", nargs="*", default=[], help="held-out shards for the validation loss")
    ap.add_argument("--val-batches", type=int, default=16, help="validation batches (of --batch-size) held in memory")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--wdl-lambda", type=float, default=0.7, help="weight of the score-derived WDL vs the game result")
    ap.add_argument("--score-scale", type=float, default=340.0)
    ap.add_argument("--score-offset", type=float, default=270.0)
    ap.add_argument("--use-mlh", action="store_true", help="value: train auxiliary Moves-Left Head on records with plies_left > 0")
    ap.add_argument("--mlh-weight", type=float, default=0.05, help="value: weight of SmoothL1 MLH loss")
    ap.add_argument("--no-see", action="store_true", help="policy: bucket table without SEE doubling")
    ap.add_argument("--policy-target", choices=["dist", "auto"], default="auto",
                    help="policy: 'dist' uses only records with a visit distribution; 'auto' also uses the played move of game records as a one-hot target")
    ap.add_argument("--policy-temp", type=float, default=1.0,
                    help="policy: temperature scaling applied to teacher visit distributions")
    ap.add_argument("--ce-loss", action="store_true",
                    help="policy: report raw cross-entropy instead of KL divergence")
    ap.add_argument("--no-amp", action="store_true",
                    help="disable bfloat16 autocast on CUDA")
    ap.add_argument("--no-factoriser", action="store_true")
    ap.add_argument("--fresh-opt", action="store_true",
                    help="when --resume is set, load weights only and reset optimizer/step")
    ap.add_argument("--shuffle-buffer", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume")
    ap.add_argument("--export", help="write the .nn file here at the end")
    return ap.parse_args()


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    total = max(1, args.steps - args.warmup)
    t = min(1.0, (step - args.warmup) / total)
    if args.schedule == "exp":
        return args.lr * (args.lr_final / args.lr) ** t
    if args.schedule == "flat-cosine":
        if t < args.flat_frac:
            return args.lr
        t = (t - args.flat_frac) / max(1e-9, 1.0 - args.flat_frac)
    return args.lr_final + 0.5 * (args.lr - args.lr_final) * (1.0 + math.cos(math.pi * t))


def load_validation(args, see):
    if not args.val_shards:
        return []
    ds = RecordDataset(args.val_shards, args.batch_size, max(args.batch_size, 4096), 12345,
                       require_dist=(args.net == "policy"), see=see, loop=False,
                       move_fallback=(args.net == "policy" and args.policy_target == "auto"))
    batches = []
    for b in ds:
        batches.append(b)
        if len(batches) >= args.val_batches:
            break
    return batches


@torch.no_grad()
def validate(model, batches, args, device, use_amp):
    model.eval()
    total, n_total = 0.0, 0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.amp.autocast("cpu", enabled=False)
    for b in batches:
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        n = b["n"]
        with amp_ctx:
            if args.net == "value":
                loss = value_loss(model(b), value_target(b, args.wdl_lambda, args.score_scale, args.score_offset))
            else:
                logits, seg = model(b)
                loss = policy_loss(logits, seg, b["mv_visits"], n,
                                   temp=args.policy_temp, kl=not args.ce_loss)
        total += loss.item() * n
        n_total += n
    model.train()
    return total / max(1, n_total)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    use_amp = (device.type == "cuda") and (not args.no_amp) and torch.cuda.is_bf16_supported()
    see = not args.no_see
    qat = not args.no_qat
    l1 = args.l1 or (1024 if args.net == "value" else 4096)
    l2 = args.l2 or (128 if (args.net == "value" and args.spatial_trunk) else (256 if (args.net == "value" and args.int8_trunk) else jhbr5.VALUE_L2))
    l3 = args.fuse_h if (args.net == "value" and args.spatial_trunk) else (args.res_blocks if (args.net == "value" and args.int8_trunk) else (args.l3 or jhbr5.VALUE_L3))

    if args.net == "value":
        if args.spatial_trunk:
            model = FS7SpatialValueNet(l1=l1, sparse_dim=l2, sp_channels=args.sp_channels,
                                       sp_blocks=args.sp_blocks, fuse_h=args.fuse_h,
                                       factorise=not args.no_factoriser, use_mlh=args.use_mlh, qat=qat)
        else:
            model = ValueNet(l1, factorise=not args.no_factoriser, use_mlh=args.use_mlh,
                             l2=l2, l3=l3, use_l2_skip=args.use_l2_skip,
                             int8_trunk=args.int8_trunk, num_res_blocks=args.res_blocks, qat=qat)
    else:
        model = PolicyNet(l1, see=see, factorise=not args.no_factoriser,
                          h1=args.policy_h1, h2=args.policy_h2,
                          use_move_feats=args.use_move_feats, qat=qat)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["state_dict"])
        if not args.fresh_opt:
            opt.load_state_dict(ck["optimizer"])
            step = ck["step"]
        print(f"resumed from {args.resume} at step {step} (fresh_opt={args.fresh_opt})")

    ds = RecordDataset(args.shards, args.batch_size, args.shuffle_buffer, args.seed,
                       require_dist=(args.net == "policy"), see=see, loop=True,
                       move_fallback=(args.net == "policy" and args.policy_target == "auto"))
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    arch_desc = (
        f"l1={l1} l2={l2} "
        + (f"fs7_spC={args.sp_channels} spBlk={args.sp_blocks} fh={args.fuse_h} qat={qat}"
           if args.spatial_trunk
           else (f"fs6_res={args.res_blocks} qat={qat}" if args.int8_trunk else f"l3={l3}"))
        + f" l2_skip={bool(args.use_l2_skip or args.spatial_trunk)}"
        if args.net == "value"
        else (f"l1={l1} mb4_h1={args.policy_h1} h2={args.policy_h2} feats={args.use_move_feats} qat={qat}"
              if args.policy_h1 > 0 and args.policy_h2 > 0 else f"l1={l1} legacy_1layer")
    )
    print(f"{args.net} net {arch_desc} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"device={device} bf16={use_amp} shards={len(ds.paths)} feature_set_id={jhbr5.feature_set_id()}")

    def save(tag):
        ck = {"net": "fs7_spatial" if (args.net == "value" and args.spatial_trunk) else args.net,
              "l1": l1, "l2": l2 if args.net == "value" else 0,
              "l3": l3 if args.net == "value" else 0,
              "int8_trunk": bool(args.int8_trunk and not args.spatial_trunk and args.net == "value"),
              "num_res_blocks": args.res_blocks if (args.int8_trunk and not args.spatial_trunk and args.net == "value") else 0,
              "spatial_trunk": bool(args.spatial_trunk and args.net == "value"),
              "sparse_dim": l2 if (args.spatial_trunk and args.net == "value") else 0,
              "sp_channels": args.sp_channels if (args.spatial_trunk and args.net == "value") else 0,
              "sp_blocks": args.sp_blocks if (args.spatial_trunk and args.net == "value") else 0,
              "fuse_h": args.fuse_h if (args.spatial_trunk and args.net == "value") else 0,
              "policy_h1": args.policy_h1 if args.net == "policy" else 0,
              "policy_h2": args.policy_h2 if args.net == "policy" else 0,
              "use_move_feats": bool(args.use_move_feats and args.net == "policy"),
              "qat": qat,
              "use_l2_skip": bool(args.use_l2_skip and args.net == "value"),
              "see": see, "factorise": not args.no_factoriser,
              "use_mlh": bool(args.use_mlh and args.net == "value"),
              "state_dict": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
              "feature_set_id": jhbr5.feature_set_id(), "bucket_table_id": jhbr5.bucket_table_id(see)}
        torch.save(ck, os.path.join(args.out, f"ckpt_{tag}.pt"))

    val_batches = load_validation(args, see)
    if val_batches:
        print(f"validation: {sum(b['n'] for b in val_batches)} positions from {len(args.val_shards)} shard specs")
    best_val = float("inf")
    model.train()
    t0 = time.time()
    positions = 0
    running = 0.0
    it = iter(loader)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.amp.autocast("cpu", enabled=False)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            continue
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        n = batch["n"]
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        with amp_ctx:
            if args.net == "value":
                logits, pred_mlh = model.forward_with_mlh(batch)
                loss = value_loss(logits, value_target(batch, args.wdl_lambda, args.score_scale, args.score_offset))
                if pred_mlh is not None and args.mlh_weight > 0.0 and "plies_left" in batch:
                    loss = loss + args.mlh_weight * mlh_loss(pred_mlh, batch["plies_left"])
            else:
                logits, seg = model(batch)
                loss = policy_loss(logits, seg, batch["mv_visits"], n,
                                   temp=args.policy_temp, kl=not args.ce_loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.clip_weights()
        step += 1
        positions += n
        running += loss.item()
        if step % args.log_every == 0:
            dt = time.time() - t0
            vram = f" vram {torch.cuda.max_memory_allocated(device)/1e9:.2f}GB" if device.type == "cuda" else ""
            print(f"step {step} loss {running / args.log_every:.4f} lr {lr_at(step, args):.2e} "
                  f"pos/s {positions / dt:.0f}{vram}", flush=True)
            running = 0.0
        if val_batches and step % args.val_every == 0:
            v = validate(model, val_batches, args, device, use_amp)
            print(f"step {step} val_loss {v:.4f}", flush=True)
            if v < best_val:
                best_val = v
                save("best")
        if step % args.save_every == 0:
            save(step)
            save("last")
    save("last")
    if val_batches:
        print(f"final val_loss {validate(model, val_batches, args, device, use_amp):.4f} (best {best_val:.4f})")
    if args.export:
        model.eval()
        model.cpu()
        if args.net == "value":
            qb = export_value(model, args.export, DEFAULT_CALIB)
            print(f"exported {args.export} qb={qb}")
        else:
            export_policy(model, args.export)
            print(f"exported {args.export}")


if __name__ == "__main__":
    main()
