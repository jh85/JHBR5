"""Quantisation to the engine's integer formats and a NumPy reference of the
engine's integer forward pass (nnue/value_net.cc, nnue/policy_net.cc).

The reference is used by test/test_net_roundtrip.py to check the exported
file against the C++ evaluator, and by export.py to calibrate QB.
"""
import numpy as np
import torch

import jhbr5

QA = jhbr5.QA
DENSE_QW = jhbr5.DENSE_QW
DENSE_SHIFT = jhbr5.DENSE_SHIFT
DENSE_QB = QA * DENSE_QW
Q_PST = jhbr5.Q_PST
SPATIAL_EMB_Q = jhbr5.SPATIAL_EMB_Q
SPATIAL_EMB_SHIFT = jhbr5.SPATIAL_EMB_SHIFT
POLICY_QB = jhbr5.POLICY_QB
POLICY_SHIFT = jhbr5.POLICY_SHIFT
POLICY_FACTOR = jhbr5.POLICY_FACTOR


def _q(t, scale, dtype, lo, hi):
    return np.clip(np.rint(t.detach().cpu().numpy().astype(np.float64) * scale), lo, hi).astype(dtype)


def quantize_value(model, qb):
    l1 = model.l1
    l2 = getattr(model, "l2", jhbr5.VALUE_L2)
    S = model.num_stacks
    a_w = model.folded_a_weight()
    l2_w, l2_b = model.folded_l2()
    l4_w, l4_b = model.folded_l4()

    if getattr(model, "spatial_trunk", False):
        C = model.sp_channels
        fh = model.fuse_h
        fuse_in = l2 + 4 * C
        fuse_w, fuse_b = model.folded_fuse()
        out = {
            "a_w": _q(a_w, QA, np.int8, -127, 127),
            "a_b": _q(model.a.bias, QA, np.int16, -32767, 32767),
            "b_w": _q(model.b.emb.weight, QA, np.int8, -127, 127),
            "b_b": _q(model.b.bias, QA, np.int16, -32767, 32767),
            "l2_w": _q(l2_w, DENSE_QW, np.int8, -127, 127).reshape(S, l2, 3 * l1 // 2),
            "l2_b": _q(l2_b, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(S, l2),
            "sp_sq_emb": _q(model.sq_emb.weight, SPATIAL_EMB_Q, np.int16, -32767, 32767).reshape(113, C),
            "sp_pos_emb": _q(model.pos_emb.squeeze(0), SPATIAL_EMB_Q, np.int16, -32767, 32767).reshape(81, C),
            "sp_hand_emb": _q(model.hand_emb.weight, SPATIAL_EMB_Q, np.int16, -32767, 32767).reshape(76, C),
            "sp_ctx_emb": _q(model.ctx_emb.weight, SPATIAL_EMB_Q, np.int16, -32767, 32767).reshape(jhbr5.SPATIAL_CTX_INPUTS, C),
            "fuse_w": _q(fuse_w, DENSE_QW, np.int8, -127, 127).reshape(S, fh, fuse_in),
            "fuse_b": _q(fuse_b, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(S, fh),
            "l4_w": l4_w.cpu().numpy().astype(np.float32).reshape(S, 3, fh),
            "l4_b": l4_b.cpu().numpy().astype(np.float32).reshape(S, 3),
            "l2_skip_w": model.folded_l2_skip().cpu().numpy().astype(np.float32).reshape(S, 3, l2),
            "pst": _q(model.pst.weight, Q_PST, np.int16, -32767, 32767),
        }
        for b in range(model.sp_blocks_n):
            tw, tb, dw, db, c1w, c1b, c2w, c2b = model.folded_spatial_block(b)
            out[f"s{b}_tok_w"] = _q(tw, DENSE_QW, np.int8, -127, 127).reshape(81, 81)
            out[f"s{b}_tok_b"] = _q(tb, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(81)
            out[f"s{b}_dw_w"] = _q(dw, DENSE_QW, np.int8, -127, 127).reshape(C, 9)
            out[f"s{b}_dw_b"] = _q(db, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(C)
            out[f"s{b}_ch1_w"] = _q(c1w, DENSE_QW, np.int8, -127, 127).reshape(2 * C, C)
            out[f"s{b}_ch1_b"] = _q(c1b, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(2 * C)
            out[f"s{b}_ch2_w"] = _q(c2w, DENSE_QW, np.int8, -127, 127).reshape(C, 2 * C)
            out[f"s{b}_ch2_b"] = _q(c2b, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(C)
        if getattr(model, "use_mlh", False):
            mlh_w, mlh_b = model.folded_mlh()
            out["mlh_w"] = mlh_w.cpu().numpy().astype(np.float32).reshape(S, 1, fh)
            out["mlh_b"] = mlh_b.cpu().numpy().astype(np.float32).reshape(S, 1)
        return out

    if getattr(model, "int8_trunk", False):
        num_res = model.num_res_blocks
        out = {
            "a_w": _q(a_w, QA, np.int8, -127, 127),
            "a_b": _q(model.a.bias, QA, np.int16, -32767, 32767),
            "b_w": _q(model.b.emb.weight, QA, np.int8, -127, 127),
            "b_b": _q(model.b.bias, QA, np.int16, -32767, 32767),
            "l2_w": _q(l2_w, DENSE_QW, np.int8, -127, 127).reshape(S, l2, 3 * l1 // 2),
            "l2_b": _q(l2_b, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(S, l2),
            "l4_w": l4_w.cpu().numpy().astype(np.float32).reshape(S, 3, l2),
            "l4_b": l4_b.cpu().numpy().astype(np.float32).reshape(S, 3),
            "pst": _q(model.pst.weight, Q_PST, np.int16, -32767, 32767),
        }
        for r in range(num_res):
            rw1, rb1, rw2, rb2 = model.folded_res_block(r)
            out[f"r{r}_w1"] = _q(rw1, DENSE_QW, np.int8, -127, 127).reshape(S, l2, l2)
            out[f"r{r}_b1"] = _q(rb1, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(S, l2)
            out[f"r{r}_w2"] = _q(rw2, DENSE_QW, np.int8, -127, 127).reshape(S, l2, l2)
            out[f"r{r}_b2"] = _q(rb2, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(S, l2)
        if getattr(model, "use_l2_skip", False):
            l2_skip_w = model.folded_l2_skip()
            out["l2_skip_w"] = l2_skip_w.cpu().numpy().astype(np.float32).reshape(S, 3, l2)
        if getattr(model, "use_mlh", False):
            mlh_w, mlh_b = model.folded_mlh()
            out["mlh_w"] = mlh_w.cpu().numpy().astype(np.float32).reshape(S, 1, l2)
            out["mlh_b"] = mlh_b.cpu().numpy().astype(np.float32).reshape(S, 1)
        return out

    l3 = getattr(model, "l3", jhbr5.VALUE_L3)
    l3_w, l3_b = model.folded_l3()
    out = {
        "a_w": _q(a_w, QA, np.int8, -127, 127),
        "a_b": _q(model.a.bias, QA, np.int16, -32767, 32767),
        "b_w": _q(model.b.emb.weight, QA, np.int8, -127, 127),
        "b_b": _q(model.b.bias, QA, np.int16, -32767, 32767),
        "l2_w": _q(l2_w, qb, np.int16, -32767, 32767).reshape(S, l2, 3 * l1 // 2),
        "l2_b": _q(l2_b, qb, np.int16, -32767, 32767).reshape(S, l2),
        "l3_w": l3_w.cpu().numpy().astype(np.float32).reshape(S, l3, l2),
        "l3_b": l3_b.cpu().numpy().astype(np.float32).reshape(S, l3),
        "l4_w": l4_w.cpu().numpy().astype(np.float32).reshape(S, 3, l3),
        "l4_b": l4_b.cpu().numpy().astype(np.float32).reshape(S, 3),
        "pst": _q(model.pst.weight, Q_PST, np.int16, -32767, 32767),
    }
    if getattr(model, "use_l2_skip", False):
        l2_skip_w = model.folded_l2_skip()
        out["l2_skip_w"] = l2_skip_w.cpu().numpy().astype(np.float32).reshape(S, 3, l2)
    if getattr(model, "use_mlh", False):
        mlh_w, mlh_b = model.folded_mlh()
        out["mlh_w"] = mlh_w.cpu().numpy().astype(np.float32).reshape(S, 1, l3)
        out["mlh_b"] = mlh_b.cpu().numpy().astype(np.float32).reshape(S, 1)
    return out


def quantize_policy(model):
    l1 = model.l1
    out_w, out_b = model.folded_out()
    if getattr(model, "deep_trunk", False):
        out = {
            "l1_w": _q(model.hidden.emb.weight, QA, np.int8, -127, 127),
            "l1_b": _q(model.hidden.bias, QA, np.int16, -32767, 32767),
            "h1_w": _q(model.h1_lin.weight, DENSE_QW, np.int8, -127, 127).reshape(model.h1, l1 // 2),
            "h1_b": _q(model.h1_lin.bias, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(model.h1),
            "h2_w": _q(model.h2_lin.weight, DENSE_QW, np.int8, -127, 127).reshape(model.h2, model.h1),
            "h2_b": _q(model.h2_lin.bias, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(model.h2),
            "out_w": _q(out_w, DENSE_QW, np.int8, -127, 127).reshape(model.rows, model.h2),
            "out_b": _q(out_b, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(model.rows),
        }
        if getattr(model, "use_move_feats", False):
            out["mv_w"] = _q(model.mv_head.weight, DENSE_QW, np.int8, -127, 127).reshape(jhbr5.POLICY_MOVE_FEATS, model.h2)
            out["mv_b"] = _q(model.mv_head.bias, DENSE_QB, np.int32, -(1 << 30), 1 << 30).reshape(jhbr5.POLICY_MOVE_FEATS)
        return out
    return {
        "l1_w": _q(model.hidden.emb.weight, QA, np.int8, -127, 127),
        "l1_b": _q(model.hidden.bias, QA, np.int16, -32767, 32767),
        "out_w": _q(out_w, QA, np.int8, -127, 127).reshape(model.rows, l1 // 2),
        "out_b": _q(out_b, QA, np.int16, -32767, 32767).reshape(model.rows),
    }


def _acc(w, b, idx):
    acc = b.astype(np.int32) + w[idx].astype(np.int32).sum(axis=0)
    assert acc.min() >= -32768 and acc.max() <= 32767, "int16 accumulator overflow"
    return acc


def _pairwise(acc, shift):
    h = acc.shape[0] // 2
    a = np.clip(acc[:h], 0, QA).astype(np.int32)
    b = np.clip(acc[h:], 0, QA).astype(np.int32)
    return (a * b) >> shift


def _screlu(x):
    return np.clip(x, 0.0, 1.0) ** 2


def _int_screlu(acc, bias):
    c = np.clip((acc.astype(np.int32) + bias.astype(np.int32) + 32) >> DENSE_SHIFT, 0, QA)
    return np.minimum((c * c) >> 7, 127).astype(np.int8)


def value_forward_q(t, qb, a_us, a_them, b_idx, b_slot_idx, v_bucket, p_idx=None):
    """Integer reference; returns (win, draw, loss) as float32 and the raw L2 sums."""
    if "sp_sq_emb" in t:
        assert p_idx is not None, "p_idx required for FS7 spatial value_forward_q"
        act = np.minimum(
            np.concatenate([_pairwise(_acc(t["a_w"], t["a_b"], a_us), 7),
                            _pairwise(_acc(t["a_w"], t["a_b"], a_them), 7),
                            _pairwise(_acc(t["b_w"], t["b_b"], b_idx), 7)]),
            127,
        ).astype(np.int8)
        s = t["l2_w"][v_bucket].astype(np.int32) @ act.astype(np.int32)
        s_feat = _int_screlu(s, t["l2_b"][v_bucket])

        C = t["sp_sq_emb"].shape[1]
        board_slots = jhbr5.NUM_SLOTS - 76
        pol_board_end = board_slots * 4
        pol_hand_end = pol_board_end + 76
        grid_id = np.full(81, 112, dtype=np.int64)
        own_ksq, opp_ksq = 0, 0
        global_acc = np.zeros(C, dtype=np.int32)
        for idx in np.asarray(p_idx, dtype=np.int64):
            if idx < pol_board_end:
                flags = idx // board_slots
                rem = idx % board_slots
                piece_id = rem // 81
                msq = rem % 81
                grid_id[msq] = piece_id * 4 + flags
                if piece_id == 0:
                    own_ksq = int(msq)
                elif piece_id == 14:
                    opp_ksq = int(msq)
            elif idx < pol_hand_end:
                global_acc += t["sp_hand_emb"][idx - pol_board_end].astype(np.int32)
            else:
                global_acc += t["sp_ctx_emb"][idx - pol_hand_end].astype(np.int32)
        emb_round = 1 << (SPATIAL_EMB_SHIFT - 1)
        x_raw = (global_acc[None, :] + t["sp_sq_emb"][grid_id].astype(np.int32)
                 + t["sp_pos_emb"].astype(np.int32) + emb_round) >> SPATIAL_EMB_SHIFT
        x = np.clip(x_raw, 0, 127).astype(np.int8)

        blk = 0
        while f"s{blk}_tok_w" in t:
            xt = x.T.astype(np.int32)  # [C, 81]
            tok_acc = xt @ t[f"s{blk}_tok_w"].astype(np.int32).T  # [C, 81]
            # 3x3 depthwise conv with zero padding on [C, 9, 9]
            grid = xt.reshape(C, 9, 9)
            pad = np.pad(grid, ((0, 0), (1, 1), (1, 1)), mode="constant")
            dw_w = t[f"s{blk}_dw_w"].astype(np.int32).reshape(C, 3, 3)
            dw_acc = np.zeros((C, 9, 9), dtype=np.int32)
            for dr in range(3):
                for df in range(3):
                    dw_acc += pad[:, dr:dr + 9, df:df + 9] * dw_w[:, dr:dr + 1, df:df + 1]
            tot = tok_acc + dw_acc.reshape(C, 81) + t[f"s{blk}_tok_b"][None, :].astype(np.int32) + t[f"s{blk}_dw_b"][:, None].astype(np.int32)
            delta = (tot + 32) >> DENSE_SHIFT
            h = np.clip(xt + delta, 0, 127).T.astype(np.int8)

            c1 = h.astype(np.int32) @ t[f"s{blk}_ch1_w"].astype(np.int32).T
            mid = _int_screlu(c1, t[f"s{blk}_ch1_b"][None, :])
            c2 = mid.astype(np.int32) @ t[f"s{blk}_ch2_w"].astype(np.int32).T
            d2 = (c2 + t[f"s{blk}_ch2_b"][None, :].astype(np.int32) + 32) >> DENSE_SHIFT
            x = np.clip(h.astype(np.int32) + d2, 0, 127).astype(np.int8)
            blk += 1

        g_mean = np.clip((x.astype(np.int32).sum(axis=0) + 40) // 81, 0, 127).astype(np.int8)
        g_max = x.max(axis=0).astype(np.int8)
        fused = np.concatenate([s_feat, g_mean, g_max, x[own_ksq], x[opp_ksq]])
        fa = t["fuse_w"][v_bucket].astype(np.int32) @ fused.astype(np.int32)
        fh = _int_screlu(fa, t["fuse_b"][v_bucket])
        inv_qa = np.float32(1.0 / QA)
        z = t["l4_b"][v_bucket] + (t["l4_w"][v_bucket] @ fh.astype(np.float32)) * inv_qa
        if "l2_skip_w" in t:
            z = z + (t["l2_skip_w"][v_bucket] @ s_feat.astype(np.float32)) * inv_qa
        z = z + t["pst"][b_slot_idx].astype(np.int32).sum(axis=0).astype(np.float32) / np.float32(Q_PST)
        e = np.exp(z - z.max())
        return (e / e.sum()).astype(np.float32), s.astype(np.int64)

    if t["l2_w"].dtype == np.int8:
        act = np.minimum(
            np.concatenate([_pairwise(_acc(t["a_w"], t["a_b"], a_us), 7),
                            _pairwise(_acc(t["a_w"], t["a_b"], a_them), 7),
                            _pairwise(_acc(t["b_w"], t["b_b"], b_idx), 7)]),
            127,
        ).astype(np.int8)
        s = t["l2_w"][v_bucket].astype(np.int32) @ act.astype(np.int32)
        h0 = _int_screlu(s, t["l2_b"][v_bucket])
        h = h0.copy()
        r = 0
        while f"r{r}_w1" in t:
            a1 = t[f"r{r}_w1"][v_bucket].astype(np.int32) @ h.astype(np.int32)
            mid = _int_screlu(a1, t[f"r{r}_b1"][v_bucket])
            a2 = t[f"r{r}_w2"][v_bucket].astype(np.int32) @ mid.astype(np.int32)
            delta = (a2 + t[f"r{r}_b2"][v_bucket].astype(np.int32) + 32) >> DENSE_SHIFT
            h = np.clip(h.astype(np.int32) + delta, 0, 127).astype(np.int8)
            r += 1
        inv_qa = np.float32(1.0 / QA)
        z = t["l4_b"][v_bucket] + (t["l4_w"][v_bucket] @ h.astype(np.float32)) * inv_qa
        if "l2_skip_w" in t:
            z = z + (t["l2_skip_w"][v_bucket] @ h0.astype(np.float32)) * inv_qa
        z = z + t["pst"][b_slot_idx].astype(np.int32).sum(axis=0).astype(np.float32) / np.float32(Q_PST)
        e = np.exp(z - z.max())
        return (e / e.sum()).astype(np.float32), s.astype(np.int64)

    act = np.concatenate([_pairwise(_acc(t["a_w"], t["a_b"], a_us), 0),
                          _pairwise(_acc(t["a_w"], t["a_b"], a_them), 0),
                          _pairwise(_acc(t["b_w"], t["b_b"], b_idx), 0)]).astype(np.int64)
    s = t["l2_w"][v_bucket].astype(np.int64) @ act  # [16]
    x = ((s.astype(np.float32) / np.float32(QA * QA)) + t["l2_b"][v_bucket].astype(np.float32)) / np.float32(qb)
    sx = _screlu(x).astype(np.float32)
    y = t["l3_w"][v_bucket] @ sx + t["l3_b"][v_bucket]
    z = t["l4_w"][v_bucket] @ _screlu(y).astype(np.float32) + t["l4_b"][v_bucket]
    if "l2_skip_w" in t:
        z = z + t["l2_skip_w"][v_bucket] @ sx
    z = z + t["pst"][b_slot_idx].astype(np.int32).sum(axis=0).astype(np.float32) / np.float32(Q_PST)
    e = np.exp(z - z.max())
    return (e / e.sum()).astype(np.float32), s


def policy_forward_q(t, p_idx, buckets, tact_masks=None):
    acc = _acc(t["l1_w"], t["l1_b"], p_idx)
    if "h1_w" in t:
        act = np.minimum(_pairwise(acc, 7), 127).astype(np.int8)
        a1 = t["h1_w"].astype(np.int32) @ act.astype(np.int32)
        h1 = _int_screlu(a1, t["h1_b"])
        a2 = t["h2_w"].astype(np.int32) @ h1.astype(np.int32)
        h2 = _int_screlu(a2, t["h2_b"])
        inv_scale = np.float32(1.0 / DENSE_QB)
        dots = t["out_w"][buckets].astype(np.int32) @ h2.astype(np.int32)
        logits = (dots + t["out_b"][buckets].astype(np.int32)).astype(np.float32) * inv_scale
        if "mv_w" in t:
            assert tact_masks is not None, "tact_masks required for MB4 policy with mv_w"
            f_dots = t["mv_w"].astype(np.int32) @ h2.astype(np.int32)
            feat_scores = (f_dots + t["mv_b"].astype(np.int32)).astype(np.float32) * inv_scale
            shifts = np.arange(jhbr5.POLICY_MOVE_FEATS, dtype=np.int32)
            bits = ((np.asarray(tact_masks, dtype=np.int32)[:, None] >> shifts) & 1).astype(np.float32)
            logits = logits + bits @ feat_scores
        return logits
    hl = _pairwise(acc, POLICY_SHIFT).astype(np.int64)
    rows = t["out_w"][buckets].astype(np.int64)  # [M, l1/2]
    dots = rows @ hl
    pre = dots.astype(np.float32) / np.float32(QA * POLICY_FACTOR) + t["out_b"][buckets].astype(np.float32)
    return pre / np.float32(POLICY_QB)


def calibrate_qb(model, feature_sets, max_qb=1024, headroom=8):
    """Largest power-of-two QB <= max_qb such that |L2 sum| * headroom < 2^31 across
    all phase stacks on the calibration positions (docs/DESIGN.md §3.4)."""
    t = quantize_value(model, 1)
    l2_w, _ = model.folded_l2()
    w2 = l2_w.cpu().numpy().astype(np.float64)  # [S, L2, 3*l1/2]
    worst = 0.0
    for item in feature_sets:
        a_us, a_them, b_idx = item[0], item[1], item[2]
        act = np.concatenate([_pairwise(_acc(t["a_w"], t["a_b"], a_us), 0),
                              _pairwise(_acc(t["a_w"], t["a_b"], a_them), 0),
                              _pairwise(_acc(t["b_w"], t["b_b"], b_idx), 0)]).astype(np.float64)
        for s in range(w2.shape[0]):
            worst = max(worst, np.abs(w2[s] @ act).max())
    qb = max_qb
    while qb > 1 and worst * qb * headroom >= 2.0 ** 31:
        qb //= 2
    return qb
