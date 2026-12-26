#!/usr/bin/env python3
"""Export a trained checkpoint to the engine's .nn format (docs/NNUE_FORMAT.md).

  python train/export.py --checkpoint ckpt.pt --out value.nn [--calib-sfens file]
"""
import argparse
import sys

import numpy as np
import torch

import jhbr5
from model import FS7SpatialValueNet, PolicyNet, ValueNet
from quantized import calibrate_qb, quantize_policy, quantize_value

DEFAULT_CALIB = [
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "ln1g1g1nl/1ks2r1b1/1pppp1spp/p4pp2/9/2P1P4/PPSP1PPPP/1BG1R2S1/LN1GK2NL w - 1",
    "l2g4l/1ks1g4/2n1s1n2/pp1pppb1p/2p3ppP/P1P1PSP2/1PSP1PN2/1KGB3R1/LN1G4L w Rp 1",
    "ln4knl/2s1g2g1/p1pp1s1pp/1p2p1p2/4P1P2/2PP1P3/PPS3N1P/2GS3R1/LN1GK3L b BRbp 1",
    "l3k2nl/6g2/p1ns1p1pp/2ppp1p2/1p7/2PPPP3/PPS2SPPP/2G1K1R2/LN5NL w BGRbgs 1",
    "l1r4nl/2g1k1g2/p2pspspp/2p1p1p2/1p7/2P1P4/PP1PSPPPP/2GK2S1R/LN3G1NL b BNbp 1",
]


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    if ck.get("net") == "fs7_spatial" or "sp_proj_shared.weight" in sd:
        b_rows = sd["b.emb.weight"].shape[0]
        l1 = ck.get("l1", sd["a.emb.weight"].shape[1])
        sparse_dim = ck.get("sparse_dim", sd["sp_proj_shared.weight"].shape[0])
        sp_channels = ck.get("sp_channels", sd["sq_emb.weight"].shape[1])
        sp_blocks = ck.get("sp_blocks", sum(1 for k in sd if k.startswith("blocks.") and k.endswith(".tok_lin.weight")))
        fuse_h = ck.get("fuse_h", sd["fuse_shared.weight"].shape[0])
        use_mlh = ck.get("use_mlh", "mlh_shared.weight" in sd)
        model = FS7SpatialValueNet(
            l1=l1, sparse_dim=sparse_dim, sp_channels=sp_channels,
            sp_blocks=sp_blocks, fuse_h=fuse_h,
            factorise=ck.get("factorise", "p.weight" in sd),
            use_mlh=use_mlh, qat=ck.get("qat", True), group_b_inputs=b_rows,
        )
    elif ck["net"] == "value":
        b_rows = sd["b.emb.weight"].shape[0]
        int8_trunk = ck.get("int8_trunk", "l3_shared.weight" not in sd)
        l2 = ck.get("l2", sd["l2_shared.weight"].shape[0])
        if int8_trunk:
            num_res = ck.get("num_res_blocks", sum(1 for k in sd if k.startswith("res_blocks.") and k.endswith(".w1_shared.weight")))
            l3 = num_res
        else:
            num_res = 0
            l3 = ck.get("l3", sd["l3_shared.weight"].shape[0])
        use_mlh = ck.get("use_mlh", "mlh_shared.weight" in sd)
        use_l2_skip = ck.get("use_l2_skip", "l2_skip_shared.weight" in sd)
        model = ValueNet(ck["l1"], factorise=ck.get("factorise", True),
                         use_mlh=use_mlh, group_b_inputs=b_rows, l2=l2, l3=l3,
                         use_l2_skip=use_l2_skip, int8_trunk=int8_trunk,
                         num_res_blocks=num_res, qat=ck.get("qat", True))
    else:
        h1 = ck.get("policy_h1", sd["h1_lin.weight"].shape[0] if "h1_lin.weight" in sd else 0)
        h2 = ck.get("policy_h2", sd["h2_lin.weight"].shape[0] if "h2_lin.weight" in sd else 0)
        use_move_feats = ck.get("use_move_feats", "mv_head.weight" in sd)
        model = PolicyNet(ck["l1"], see=ck.get("see", True), factorise=ck.get("factorise", True),
                          h1=h1, h2=h2, use_move_feats=use_move_feats, qat=ck.get("qat", True))
    model.load_state_dict(sd)
    model.eval()
    return ck, model


def export_value(model, out_path, calib_sfens, max_qb=1024):
    if getattr(model, "spatial_trunk", False):
        qb = jhbr5.DENSE_QW
        t = quantize_value(model, qb)
        jhbr5.write_net(out_path, jhbr5.NET_KIND_VALUE, [model.l1, model.l1, model.l1, model.num_stacks],
                        model.sparse_dim, model.fuse_h, jhbr5.QA, qb, jhbr5.Q_PST, False, t)
        return qb
    if getattr(model, "int8_trunk", False):
        qb = jhbr5.DENSE_QW
        t = quantize_value(model, qb)
        jhbr5.write_net(out_path, jhbr5.NET_KIND_VALUE, [model.l1, model.l1, model.l1, model.num_stacks],
                        model.l2, model.num_res_blocks, jhbr5.QA, qb, jhbr5.Q_PST, False, t)
        return qb
    feats = [jhbr5.value_features(s) for s in calib_sfens]
    qb = calibrate_qb(model, feats, max_qb=max_qb)
    t = quantize_value(model, qb)
    l2 = getattr(model, "l2", jhbr5.VALUE_L2)
    l3 = getattr(model, "l3", jhbr5.VALUE_L3)
    jhbr5.write_net(out_path, jhbr5.NET_KIND_VALUE, [model.l1, model.l1, model.l1, model.num_stacks],
                    l2, l3, jhbr5.QA, qb, jhbr5.Q_PST, False, t)
    return qb


def export_policy(model, out_path):
    t = quantize_policy(model)
    if getattr(model, "deep_trunk", False):
        jhbr5.write_net(out_path, jhbr5.NET_KIND_POLICY, [model.l1, 0, 0, 0], model.h1, model.h2,
                        jhbr5.QA, jhbr5.DENSE_QW, jhbr5.Q_PST, model.see, t)
    else:
        jhbr5.write_net(out_path, jhbr5.NET_KIND_POLICY, [model.l1, 0, 0, 0], 0, 0,
                        jhbr5.QA, jhbr5.POLICY_QB, jhbr5.Q_PST, model.see, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-sfens", help="file of sfens for QB calibration (value nets)")
    ap.add_argument("--max-qb", type=int, default=1024)
    args = ap.parse_args()
    ck, model = load_checkpoint(args.checkpoint)
    if ck["net"] in ("value", "fs7_spatial"):
        sfens = DEFAULT_CALIB
        if args.calib_sfens:
            with open(args.calib_sfens) as f:
                sfens = [l.split("\t")[0].strip() for l in f if l.strip()][:4096]
        qb = export_value(model, args.out, sfens, args.max_qb)
        print(f"wrote {args.out}: {ck['net']} l1={model.l1} qb={qb}")
    else:
        export_policy(model, args.out)
        print(f"wrote {args.out}: policy l1={model.l1} see={model.see} rows={model.rows}")


if __name__ == "__main__":
    sys.exit(main())
