"""Quantisation to the engine's integer formats and a NumPy reference of the
engine's integer forward pass (nnue/value_net.cc, nnue/policy_net.cc).

The reference is used by test/test_net_roundtrip.py to check the exported
file against the C++ evaluator, and by export.py to calibrate QB.
"""
import numpy as np
import torch

import jhbr5

QA = jhbr5.QA
Q_PST = jhbr5.Q_PST
POLICY_QB = jhbr5.POLICY_QB
POLICY_SHIFT = jhbr5.POLICY_SHIFT
POLICY_FACTOR = jhbr5.POLICY_FACTOR


def _q(t, scale, dtype, lo, hi):
    return np.clip(np.rint(t.detach().cpu().numpy().astype(np.float64) * scale), lo, hi).astype(dtype)


def quantize_value(model, qb):
    l1 = model.l1
    l2 = getattr(model, "l2", jhbr5.VALUE_L2)
    l3 = getattr(model, "l3", jhbr5.VALUE_L3)
    S = model.num_stacks
    a_w = model.folded_a_weight()
    l2_w, l2_b = model.folded_l2()
    l3_w, l3_b = model.folded_l3()
    l4_w, l4_b = model.folded_l4()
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


def value_forward_q(t, qb, a_us, a_them, b_idx, b_slot_idx, v_bucket):
    """Integer reference; returns (win, draw, loss) as float32 and the raw L2 sums."""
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


def policy_forward_q(t, p_idx, buckets):
    acc = _acc(t["l1_w"], t["l1_b"], p_idx)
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
