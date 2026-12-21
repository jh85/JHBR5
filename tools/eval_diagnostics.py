#!/usr/bin/env python3
"""Bucketed validation diagnostics for JHBR5 ValueNet and PolicyNet.

Evaluates exported checkpoints (PyTorch .pt) on game-disjoint .rec validation
shards and reports cleanly split metrics:
  ValueNet:
    - WDL cross-entropy, score MAE, calibration bias (pred_score - target_score)
    - Split by: overall, quiet vs. non-quiet (in-check or capture-pending),
      and phase (opening: v_bucket 0-1, middlegame: 2-4, endgame: 5-7).
  PolicyNet:
    - Top-1 accuracy, Top-5 accuracy, KL divergence vs. target distribution
    - Split by: overall, board moves vs. drops (by argmax target move),
      and quiet vs. tactical (in-check or capture/check target).

Usage:
  PYTHONPATH=build:train python tools/eval_diagnostics.py \
      --shards data/val/*.rec --value-ckpt runs/v0/ckpt_best.pt --policy-ckpt runs/p0/ckpt_best.pt \
      --max-positions 50000 --device cuda
"""
import argparse
import glob
import json
import math
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "build"))
sys.path.insert(0, os.path.join(REPO, "train"))

import cshogi  # noqa: E402
import jhbr5  # noqa: E402
from export import load_checkpoint  # noqa: E402
from model import wdl_from_score  # noqa: E402


def iter_records(paths, max_positions=0):
    count = 0
    for path in paths:
        with open(path, "rb") as f:
            magic = f.read(16)
            if magic[:7] != b"JHBR5RC":
                continue
            while True:
                head = f.read(44)
                if len(head) < 44:
                    break
                sfen32, score, move16, ply, result, flags, n_dist, _ = struct.unpack("<32shHHbBHH", head)
                dist_raw = f.read(4 * n_dist) if n_dist else b""
                dist = []
                for i in range(n_dist):
                    mv, vis = struct.unpack_from("<HH", dist_raw, 4 * i)
                    dist.append((mv, vis))
                yield sfen32, score, move16, ply, result, flags, dist
                count += 1
                if max_positions and count >= max_positions:
                    return


def classify_position(sfen, best_move_usi=None):
    """Classify quiet vs non-quiet (in-check or capture/promo/check pending)."""
    b = cshogi.Board(sfen)
    in_check = b.is_check()
    is_drop_target = False
    target_tactical = in_check
    if best_move_usi:
        is_drop_target = ("*" in best_move_usi)
        if not is_drop_target:
            try:
                m = b.move_from_usi(best_move_usi)
                if cshogi.move_cap(m) != 0 or cshogi.move_is_promotion(m):
                    target_tactical = True
                if not target_tactical:
                    b.push(m)
                    if b.is_check():
                        target_tactical = True
                    b.pop()
            except Exception:
                pass
        else:
            try:
                m = b.move_from_usi(best_move_usi)
                b.push(m)
                if b.is_check():
                    target_tactical = True
                b.pop()
            except Exception:
                pass
    # Capture pending: any legal capture exists
    capture_pending = False
    if not in_check:
        for m in b.legal_moves:
            if cshogi.move_cap(m) != 0:
                capture_pending = True
                break
    non_quiet = in_check or capture_pending
    return {
        "in_check": in_check,
        "non_quiet": non_quiet,
        "is_drop_target": is_drop_target,
        "target_tactical": target_tactical,
    }


def phase_name(v_bucket):
    if v_bucket <= 1:
        return "opening"
    if v_bucket <= 4:
        return "middlegame"
    return "endgame"


def eval_models(args):
    paths = []
    for spec in args.shards:
        paths += sorted(glob.glob(spec)) or [spec]
    device = torch.device(args.device)

    v_model = load_checkpoint(args.value_ckpt)[1].to(device).eval() if args.value_ckpt else None
    p_model = load_checkpoint(args.policy_ckpt)[1].to(device).eval() if args.policy_ckpt else None

    v_buckets = {k: {"n": 0, "ce": 0.0, "mae": 0.0, "bias": 0.0}
                 for k in ["all", "quiet", "non_quiet", "opening", "middlegame", "endgame"]}
    p_buckets = {k: {"n": 0, "top1": 0, "top5": 0, "kl": 0.0}
                 for k in ["all", "board", "drop", "quiet", "tactical"]}

    # Batch buffers
    batch_items = []

    @torch.no_grad()
    def flush():
        if not batch_items:
            return
        n = len(batch_items)
        if v_model is not None:
            a_us, a_them, b_idx, b_slot = [], [], [], []
            a_us_off, a_them_off, b_off, b_slot_off = [0], [0], [0], [0]
            v_bkt, scores, results = [], [], []
            for it in batch_items:
                au, at, bb, bs, vb = it["v_feats"]
                a_us.append(au); a_us_off.append(a_us_off[-1] + len(au))
                a_them.append(at); a_them_off.append(a_them_off[-1] + len(at))
                b_idx.append(bb); b_off.append(b_off[-1] + len(bb))
                b_slot.append(bs); b_slot_off.append(b_slot_off[-1] + len(bs))
                v_bkt.append(vb)
                scores.append(it["score"])
                results.append(it["result"])
            au_cat = np.concatenate(a_us) if a_us else np.zeros(0, dtype=np.int64)
            at_cat = np.concatenate(a_them) if a_them else np.zeros(0, dtype=np.int64)
            vb_batch = {
                "a_us_idx": torch.from_numpy(au_cat).to(device),
                "a_us_off": torch.tensor(a_us_off, dtype=torch.long, device=device),
                "a_us_kp": torch.from_numpy(jhbr5.kprel_index(au_cat)).to(device),
                "a_them_idx": torch.from_numpy(at_cat).to(device),
                "a_them_off": torch.tensor(a_them_off, dtype=torch.long, device=device),
                "a_them_kp": torch.from_numpy(jhbr5.kprel_index(at_cat)).to(device),
                "b_idx": torch.from_numpy(np.concatenate(b_idx)).to(device),
                "b_off": torch.tensor(b_off, dtype=torch.long, device=device),
                "b_slot_idx": torch.from_numpy(np.concatenate(b_slot)).to(device),
                "b_slot_off": torch.tensor(b_slot_off, dtype=torch.long, device=device),
                "v_bucket": torch.tensor(v_bkt, dtype=torch.long, device=device),
            }
            logits = v_model(vb_batch)
            logp = torch.log_softmax(logits, dim=1)
            probs = logp.exp()
            sc_t = torch.tensor(scores, dtype=torch.float32, device=device)
            res_t = torch.tensor(results, dtype=torch.float32, device=device)
            fl_t = torch.tensor([it["flags"] for it in batch_items], dtype=torch.long, device=device)
            soft = wdl_from_score(sc_t, args.score_scale, args.score_offset)
            hard = torch.stack([(res_t > 0.5).float(), (res_t.abs() < 0.5).float(), (res_t < -0.5).float()], dim=1)
            no_outcome = ((fl_t & 32) != 0).unsqueeze(1)
            eff_lam = torch.where(no_outcome, torch.ones_like(soft[:, :1]),
                                  torch.full_like(soft[:, :1], float(args.wdl_lambda)))
            tgt = eff_lam * soft + (1.0 - eff_lam) * hard
            ce = -(tgt * logp).sum(dim=1).cpu().numpy()
            pred_s = (probs[:, 0] + 0.5 * probs[:, 1]).cpu().numpy()
            tgt_s = (tgt[:, 0] + 0.5 * tgt[:, 1]).cpu().numpy()
            for i, it in enumerate(batch_items):
                meta = it["meta"]
                keys = ["all", "non_quiet" if meta["non_quiet"] else "quiet", phase_name(v_bkt[i])]
                err = float(pred_s[i] - tgt_s[i])
                for k in keys:
                    d = v_buckets[k]
                    d["n"] += 1
                    d["ce"] += float(ce[i])
                    d["mae"] += abs(err)
                    d["bias"] += err

        if p_model is not None:
            p_items = [it for it in batch_items if it["p_ok"]]
            if p_items:
                pn = len(p_items)
                p_idx, p_off = [], [0]
                mv_bk, mv_off = [], [0]
                mv_tact = []
                use_mv_feats = getattr(p_model, "use_move_feats", False)
                for it in p_items:
                    pf = it["p_feats"]
                    p_idx.append(pf); p_off.append(p_off[-1] + len(pf))
                    bks = it["mv_buckets"]
                    mv_bk.append(bks); mv_off.append(mv_off[-1] + len(bks))
                    if use_mv_feats:
                        mv_tact.append(it["mv_tact_mask"])
                n_moves = [len(it["mv_buckets"]) for it in p_items]
                seg = torch.repeat_interleave(torch.arange(pn, device=device),
                                              torch.tensor(n_moves, dtype=torch.long, device=device))
                pb = {
                    "n": pn,
                    "p_idx": torch.from_numpy(np.concatenate(p_idx)).to(device),
                    "p_off": torch.tensor(p_off, dtype=torch.long, device=device),
                    "mv_bucket": torch.from_numpy(np.concatenate(mv_bk)).to(device),
                    "mv_off": torch.tensor(mv_off, dtype=torch.long, device=device),
                    "mv_seg": seg,
                }
                if use_mv_feats:
                    pb["mv_tact_mask"] = torch.from_numpy(np.concatenate(mv_tact)).to(device)
                logits, _ = p_model(pb)
                logits_np = logits.cpu().numpy()
                for i, it in enumerate(p_items):
                    s0, s1 = mv_off[i], mv_off[i + 1]
                    lg = logits_np[s0:s1]
                    lg = lg - lg.max()
                    ex = np.exp(lg)
                    pred_p = ex / ex.sum()
                    tgt_v = it["mv_visits"]
                    tgt_p = tgt_v / tgt_v.sum()
                    best_tgt = int(np.argmax(tgt_p))
                    order = np.argsort(-pred_p)
                    t1 = 1 if order[0] == best_tgt else 0
                    t5 = 1 if best_tgt in order[:5] else 0
                    nz = tgt_p > 0
                    kl = float((tgt_p[nz] * (np.log(tgt_p[nz]) - np.log(np.maximum(pred_p[nz], 1e-12)))).sum())
                    meta = it["meta"]
                    keys = ["all", "drop" if meta["is_drop_target"] else "board",
                            "tactical" if meta["target_tactical"] else "quiet"]
                    for k in keys:
                        d = p_buckets[k]
                        d["n"] += 1
                        d["top1"] += t1
                        d["top5"] += t5
                        d["kl"] += kl
        batch_items.clear()

    see = True if p_model is None else p_model.see
    for sfen32, score, move16, ply, result, flags, dist in iter_records(paths, args.max_positions):
        try:
            sfen = jhbr5.sfen_from_packed(sfen32, max(ply, 1))
        except RuntimeError:
            continue
        item = {"score": score, "result": result, "flags": flags, "p_ok": False}
        if v_model is not None:
            item["v_feats"] = jhbr5.value_features(sfen)
        best_usi = None
        if p_model is not None:
            moves = jhbr5.legal_moves(sfen)
            if moves:
                visits = np.zeros(len(moves), dtype=np.float32)
                if dist:
                    dist_map = {mv: vis for mv, vis in dist}
                    for j, m in enumerate(moves):
                        visits[j] = float(dist_map.get(jhbr5.move16(m), 0))
                elif move16 != 0:
                    for j, m in enumerate(moves):
                        if jhbr5.move16(m) == move16:
                            visits[j] = 1.0
                            break
                if visits.sum() > 0:
                    best_usi = moves[int(np.argmax(visits))]
                    item["p_ok"] = True
                    item["p_feats"] = jhbr5.policy_features(sfen)
                    item["mv_buckets"] = np.array([jhbr5.move_bucket(sfen, m, see) for m in moves], dtype=np.int64)
                    if getattr(p_model, "use_move_feats", False):
                        item["mv_tact_mask"] = jhbr5.move_tactical_masks(sfen, moves)
                    item["mv_visits"] = visits
        item["meta"] = classify_position(sfen, best_usi)
        batch_items.append(item)
        if len(batch_items) >= args.batch_size:
            flush()
    flush()

    report = {}
    if v_model is not None:
        report["value"] = {
            k: {"n": d["n"],
                "wdl_ce": round(d["ce"] / max(1, d["n"]), 5),
                "score_mae": round(d["mae"] / max(1, d["n"]), 5),
                "calib_bias": round(d["bias"] / max(1, d["n"]), 5)}
            for k, d in v_buckets.items()
        }
    if p_model is not None:
        report["policy"] = {
            k: {"n": d["n"],
                "top1": round(d["top1"] / max(1, d["n"]), 4),
                "top5": round(d["top5"] / max(1, d["n"]), 4),
                "kl": round(d["kl"] / max(1, d["n"]), 5)}
            for k, d in p_buckets.items()
        }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--value-ckpt")
    ap.add_argument("--policy-ckpt")
    ap.add_argument("--max-positions", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--wdl-lambda", type=float, default=0.7)
    ap.add_argument("--score-scale", type=float, default=340.0)
    ap.add_argument("--score-offset", type=float, default=270.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    eval_models(ap.parse_args())


if __name__ == "__main__":
    main()
