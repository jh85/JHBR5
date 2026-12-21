#!/usr/bin/env python3
"""Multi-phase ValueNet promotion gate for JHBR5.

Evaluates one or more ValueNet checkpoints across all phases and held-out suites:
  - val_suisho_fuka.rec  (opening vb 0-1, middlegame vb 2-4, endgame vb 5-7, all)
  - val_suisho_2ply.rec  (2-ply search-backed endgames)
  - val_perturb_fuka.rec (1-ply tactical perturbations)
  - val_perturb_2ply.rec (2-ply tactical perturbations)

Prints a unified comparison table and checks hard per-phase regression gates
against a baseline checkpoint so a gain in one phase cannot mask a regression
in another.
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.insert(0, os.path.join(ROOT, "train"))

from data import RecordDataset  # noqa: E402
from model import ValueNet, value_loss, value_target  # noqa: E402


def _filter_ragged(idx, off, keep, n_items):
    new_idx = idx[keep]
    counts = torch.zeros(n_items, dtype=torch.long)
    seg = torch.repeat_interleave(torch.arange(n_items), off[1:] - off[:-1])
    counts.index_add_(0, seg[keep], torch.ones(int(keep.sum().item()), dtype=torch.long))
    new_off = torch.zeros(n_items + 1, dtype=torch.long)
    new_off[1:] = counts.cumsum(0)
    return new_idx, new_off


def _adapt_batch_for_legacy_model(model, b, bg):
    # Legacy FS3/FS4/FS4G checkpoints (group_b_inputs < 267000) did not include
    # HalfKA king slots (tid=0: slots [76..156] and [1210..1290]) or FS5 material features.
    if model.group_b_inputs >= 267000:
        return
    n = b["n"]
    num_slots = 2344

    def non_king_slot_mask(slot_vals):
        is_k0 = (slot_vals >= 76) & (slot_vals < 76 + 81)
        is_k1 = (slot_vals >= 76 + 14 * 81) & (slot_vals < 76 + 15 * 81)
        return ~(is_k0 | is_k1)

    for key_idx, key_off, key_kp in (("a_us_idx", "a_us_off", "a_us_kp"),
                                     ("a_them_idx", "a_them_off", "a_them_kp")):
        idx = b[key_idx]
        keep = non_king_slot_mask(idx % num_slots)
        ni, no = _filter_ragged(idx, b[key_off], keep, n)
        bg[key_idx] = ni.cuda(non_blocking=True)
        bg[key_off] = no.cuda(non_blocking=True)
        if key_kp in b:
            bg[key_kp] = b[key_kp][keep].cuda(non_blocking=True)

    b_idx = b["b_idx"]
    keep_b = (b_idx < model.group_b_inputs) & ((b_idx >= num_slots) | non_king_slot_mask(b_idx))
    nb, nbo = _filter_ragged(b_idx, b["b_off"], keep_b, n)
    bg["b_idx"] = nb.cuda(non_blocking=True)
    bg["b_off"] = nbo.cuda(non_blocking=True)

    bs_idx = b["b_slot_idx"]
    keep_bs = non_king_slot_mask(bs_idx)
    nbs, nbso = _filter_ragged(bs_idx, b["b_slot_off"], keep_bs, n)
    bg["b_slot_idx"] = nbs.cuda(non_blocking=True)
    bg["b_slot_off"] = nbso.cuda(non_blocking=True)


def eval_suite(model, rec_path, wdl_lambda=0.85, by_phase=False, max_pos=50000):
    ds = RecordDataset(
        [rec_path], 8192, 8192, 1, require_dist=False, see=True, loop=False, move_fallback=False
    )
    groups = ["all", "opening", "middlegame", "endgame"] if by_phase else ["all"]
    acc = {g: {"n": 0, "ce": 0.0, "mae": 0.0, "mse": 0.0, "bias": 0.0} for g in groups}
    seen = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for b in ds:
            bg = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            _adapt_batch_for_legacy_model(model, b, bg)
            n = bg["n"]
            if seen + n > max_pos:
                break
            logits = model(bg).float()
            tgt = value_target(bg, wdl_lambda, 340.0, 270.0).float()
            probs = torch.softmax(logits, dim=-1)
            q_p = probs[:, 0] + 0.5 * probs[:, 1]
            q_t = tgt[:, 0] + 0.5 * tgt[:, 1]
            # per-sample cross-entropy
            logp = torch.log_softmax(logits, dim=-1)
            ce_vec = -(tgt * logp).sum(dim=-1)
            ae_vec = (q_p - q_t).abs()
            se_vec = (q_p - q_t) ** 2
            df_vec = q_p - q_t
            vb = bg["v_bucket"]

            def add(name, mask):
                cnt = int(mask.sum().item())
                if cnt == 0:
                    return
                acc[name]["n"] += cnt
                acc[name]["ce"] += float(ce_vec[mask].sum().item())
                acc[name]["mae"] += float(ae_vec[mask].sum().item())
                acc[name]["mse"] += float(se_vec[mask].sum().item())
                acc[name]["bias"] += float(df_vec[mask].sum().item())

            add("all", torch.ones(n, dtype=torch.bool, device=vb.device))
            if by_phase:
                add("opening", vb <= 1)
                add("middlegame", (vb >= 2) & (vb <= 4))
                add("endgame", vb >= 5)
            seen += n
    out = {}
    for g, d in acc.items():
        nn = max(1, d["n"])
        out[g] = {
            "n": d["n"],
            "ce": d["ce"] / nn,
            "mae": d["mae"] / nn,
            "rmse": (d["mse"] / nn) ** 0.5,
            "bias": d["bias"] / nn,
        }
    return out


def eval_mlh(model, rec_path, max_pos=50000):
    if not getattr(model, "use_mlh", False) or not os.path.exists(rec_path):
        return None
    ds = RecordDataset(
        [rec_path], 8192, 8192, 1, require_dist=False, see=True, loop=False, move_fallback=False
    )
    n_tot = 0
    ae = 0.0
    ae_end = 0.0
    n_end = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for b in ds:
            if n_tot >= max_pos:
                break
            bg = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            _adapt_batch_for_legacy_model(model, b, bg)
            _, pred_mlh = model.forward_with_mlh(bg)
            pl = bg["plies_left"]
            mask = pl > 0
            if not mask.any():
                continue
            pred_plies = pred_mlh[mask].float().clamp(0.0, 3.0) * 100.0
            true_plies = (pl[mask].float() - 1.0).clamp(0.0, 250.0)
            diff = (pred_plies - true_plies).abs()
            n_tot += int(mask.sum().item())
            ae += float(diff.sum().item())
            end_m = true_plies <= 40.0
            if end_m.any():
                n_end += int(end_m.sum().item())
                ae_end += float(diff[end_m].sum().item())
    if n_tot == 0:
        return None
    return {"n": n_tot, "mae_plies": ae / n_tot, "end40_mae_plies": ae_end / max(1, n_end)}


def eval_ckpt(ckpt_path, data_dir, wdl_lambda):
    ck = torch.load(ckpt_path, map_location="cpu")
    b_rows = ck["state_dict"]["b.emb.weight"].shape[0]
    l2 = ck.get("l2", ck["state_dict"]["l2_shared.weight"].shape[0])
    l3 = ck.get("l3", ck["state_dict"]["l3_shared.weight"].shape[0])
    use_mlh = ck.get("use_mlh", "mlh_shared.weight" in ck["state_dict"])
    use_l2_skip = ck.get("use_l2_skip", "l2_skip_shared.weight" in ck["state_dict"])
    m = ValueNet(ck["l1"], factorise=ck.get("factorise", True),
                 use_mlh=use_mlh, group_b_inputs=b_rows, l2=l2, l3=l3,
                 use_l2_skip=use_l2_skip).cuda().eval()
    m.load_state_dict(ck["state_dict"])
    res = {}
    res["suisho_1ply"] = eval_suite(
        m, os.path.join(data_dir, "val_suisho_fuka.rec"), wdl_lambda=wdl_lambda, by_phase=True
    )
    res["suisho_2ply"] = eval_suite(
        m, os.path.join(data_dir, "val_suisho_2ply.rec"), wdl_lambda=wdl_lambda, by_phase=False
    )
    res["perturb_1ply"] = eval_suite(
        m, os.path.join(data_dir, "val_perturb_fuka.rec"), wdl_lambda=wdl_lambda, by_phase=False
    )
    res["perturb_2ply"] = eval_suite(
        m, os.path.join(data_dir, "val_perturb_2ply.rec"), wdl_lambda=wdl_lambda, by_phase=False
    )
    ek_path = "/home/ei/Downloads/shogi/data/fs4/val_entering_king_fuka.rec"
    if os.path.exists(ek_path):
        res["entering_king"] = eval_suite(m, ek_path, wdl_lambda=wdl_lambda, by_phase=False)
    mlh_path = "/home/ei/Downloads/shogi/data/fs4/val_mlh_fuka.rec"
    res["mlh"] = eval_mlh(m, mlh_path)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="Baseline ValueNet checkpoint (.pt)")
    ap.add_argument("--candidate", required=True, help="Candidate ValueNet checkpoint (.pt)")
    ap.add_argument("--data-dir", default="/home/ei/Downloads/shogi/data/val_distill")
    ap.add_argument("--wdl-lambda", type=float, default=0.85)
    ap.add_argument("--max-open-mae", type=float, default=0.105)
    ap.add_argument("--max-mid-mae", type=float, default=0.168)
    ap.add_argument("--max-abs-bias", type=float, default=0.020)
    args = ap.parse_args()

    b = eval_ckpt(args.baseline, args.data_dir, args.wdl_lambda)
    c = eval_ckpt(args.candidate, args.data_dir, args.wdl_lambda)

    rows = [
        ("suisho_1ply/all", b["suisho_1ply"]["all"], c["suisho_1ply"]["all"]),
        ("suisho_1ply/opening", b["suisho_1ply"]["opening"], c["suisho_1ply"]["opening"]),
        ("suisho_1ply/middlegame", b["suisho_1ply"]["middlegame"], c["suisho_1ply"]["middlegame"]),
        ("suisho_1ply/endgame", b["suisho_1ply"]["endgame"], c["suisho_1ply"]["endgame"]),
        ("suisho_2ply/all", b["suisho_2ply"]["all"], c["suisho_2ply"]["all"]),
        ("perturb_1ply/all", b["perturb_1ply"]["all"], c["perturb_1ply"]["all"]),
        ("perturb_2ply/all", b["perturb_2ply"]["all"], c["perturb_2ply"]["all"]),
    ]
    if "entering_king" in b and "entering_king" in c:
        rows.append(("entering_king/all", b["entering_king"]["all"], c["entering_king"]["all"]))

    print(f"=== MULTI-PHASE GATE (wdl_lambda={args.wdl_lambda}) ===")
    print(f"Baseline : {args.baseline}")
    print(f"Candidate: {args.candidate}\n")
    print(
        f"{'Slice':24s} | {'Base CE':>7} {'Cand CE':>7} {'dCE':>7} | "
        f"{'Base MAE':>8} {'Cand MAE':>8} {'dMAE':>7} | {'CandBias':>8}"
    )
    print("-" * 92)
    for name, bd, cd in rows:
        print(
            f"{name:24s} | {bd['ce']:7.4f} {cd['ce']:7.4f} {cd['ce']-bd['ce']:+7.4f} | "
            f"{bd['mae']:8.4f} {cd['mae']:8.4f} {cd['mae']-bd['mae']:+7.4f} | {cd['bias']:+8.4f}"
        )
    if c.get("mlh"):
        ml = c["mlh"]
        print(f"\nCandidate MLH (n={ml['n']:,}): all MAE = {ml['mae_plies']:.2f} plies | endgame(<=40) MAE = {ml['end40_mae_plies']:.2f} plies")

    checks = [
        ("opening MAE <= threshold", c["suisho_1ply"]["opening"]["mae"] <= args.max_open_mae),
        ("middlegame MAE <= threshold", c["suisho_1ply"]["middlegame"]["mae"] <= args.max_mid_mae),
        ("endgame CE <= base + 0.005", c["suisho_1ply"]["endgame"]["ce"] <= b["suisho_1ply"]["endgame"]["ce"] + 0.005),
        ("2ply endgame CE <= base + 0.008", c["suisho_2ply"]["all"]["ce"] <= b["suisho_2ply"]["all"]["ce"] + 0.008),
        ("perturb 1ply CE <= base + 0.005", c["perturb_1ply"]["all"]["ce"] <= b["perturb_1ply"]["all"]["ce"] + 0.005),
        ("suisho all |bias| <= threshold", abs(c["suisho_1ply"]["all"]["bias"]) <= args.max_abs_bias),
    ]
    print("\n=== HARD GATE CHECKS ===")
    all_ok = True
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        all_ok = all_ok and ok
    print(f"\nOVERALL GATE: {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
