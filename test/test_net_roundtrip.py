#!/usr/bin/env python3
"""Round trip: PyTorch model -> quantised .nn -> C++ evaluator, compared against
the NumPy integer reference and against the float model.

  test_net_roundtrip.py --build <dir with jhbr5*.so> --eval <eval_positions> --sfens <file> [--tmp dir]

Exit 77 (ctest SKIP) if torch or the module are unavailable.
"""
import argparse
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--build", required=True)
ap.add_argument("--eval", required=True)
ap.add_argument("--sfens", required=True)
ap.add_argument("--tmp", default="/tmp")
args = ap.parse_args()

sys.path.insert(0, args.build)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
try:
    import numpy as np
    import torch
    import jhbr5
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)

from export import export_policy, export_value  # noqa: E402
from model import FS7SpatialValueNet, PolicyNet, ValueNet, pairwise  # noqa: E402
from quantized import policy_forward_q, quantize_policy, quantize_value, value_forward_q  # noqa: E402

torch.manual_seed(3)
sfens = [l.split("\t")[0].strip() for l in open(args.sfens) if l.strip()][:32]

value = ValueNet(256, factorise=True, use_mlh=True, l2=64, l3=96, use_l2_skip=True).eval()
with torch.no_grad():  # make the factorisers, phase deltas, L2 skip, MLH and PST non-trivial
    value.p.weight.uniform_(-0.05, 0.05)
    value.kp.weight.uniform_(-0.05, 0.05)
    value.kp.weight[-1].zero_()
    value.pst.weight.uniform_(-0.5, 0.5)
    value.l2_shared.weight.uniform_(-1.5, 1.5)
    value.l2_delta_w.uniform_(-0.5, 0.5)
    value.l2_delta_b.uniform_(-0.2, 0.2)
    value.l3_delta_w.uniform_(-0.2, 0.2)
    value.l4_delta_w.uniform_(-0.2, 0.2)
    value.l2_skip_shared.weight.uniform_(-0.2, 0.2)
    value.l2_skip_delta_w.uniform_(-0.1, 0.1)
    value.mlh_delta_w.uniform_(-0.1, 0.1)
policy = PolicyNet(512, see=True, factorise=True).eval()
with torch.no_grad():
    policy.out_w.weight.uniform_(-0.05, 0.05)
    policy.out_b.weight.uniform_(-0.5, 0.5)
    policy.base_out_b.weight.uniform_(-0.5, 0.5)
value.clip_weights()
policy.clip_weights()

vpath = os.path.join(args.tmp, "jhbr5_rt_value.nn")
ppath = os.path.join(args.tmp, "jhbr5_rt_policy.nn")
qb = export_value(value, vpath, sfens)
export_policy(policy, ppath)
tv = quantize_value(value, qb)
tp = quantize_policy(policy)

out = subprocess.run([args.eval, vpath, ppath, args.sfens], capture_output=True, text=True, check=True).stdout
engine = {}
cur = None
for line in out.splitlines():
    tag = line.split()[0]
    if tag == "S":
        cur = line[2:]
        engine[cur] = {"moves": {}}
    elif tag == "W":
        engine[cur]["wdl"] = np.array([float(x) for x in line.split()[1:]], dtype=np.float32)
    elif tag == "M":
        _, usi, logit = line.split()
        engine[cur]["moves"][usi] = float(logit)

fails = 0
max_wdl, max_logit, max_wdl_float, max_logit_float = 0.0, 0.0, 0.0, 0.0
for sfen in sfens:
    e = engine[sfen]
    a_us, a_them, b, b_slots, v_bucket = jhbr5.value_features(sfen)
    ref_wdl, _ = value_forward_q(tv, qb, a_us, a_them, b, b_slots, v_bucket)
    d = float(np.abs(ref_wdl - e["wdl"]).max())
    max_wdl = max(max_wdl, d)
    if d > 2e-5:
        fails += 1
        print(f"FAIL wdl {sfen}: engine {e['wdl']} ref {ref_wdl}")
    # float model for the quantisation-error report
    with torch.no_grad():
        batch = {"a_us_idx": torch.from_numpy(a_us), "a_us_off": torch.tensor([0, len(a_us)]),
                 "a_them_idx": torch.from_numpy(a_them), "a_them_off": torch.tensor([0, len(a_them)]),
                 "b_idx": torch.from_numpy(b), "b_off": torch.tensor([0, len(b)]),
                 "b_slot_idx": torch.from_numpy(b_slots), "b_slot_off": torch.tensor([0, len(b_slots)]),
                 "v_bucket": torch.tensor([v_bucket], dtype=torch.long)}
        fl = torch.softmax(value(batch), dim=1)[0].numpy()
    max_wdl_float = max(max_wdl_float, float(np.abs(fl - e["wdl"]).max()))

    moves = jhbr5.legal_moves(sfen)
    buckets = np.array([jhbr5.move_bucket(sfen, m, True) for m in moves], dtype=np.int64)
    p_idx = jhbr5.policy_features(sfen)
    ref_logits = policy_forward_q(tp, p_idx, buckets)
    for m, r in zip(moves, ref_logits):
        d = abs(float(r) - e["moves"][m])
        max_logit = max(max_logit, d)
        if d > 2e-4:
            fails += 1
            print(f"FAIL logit {sfen} {m}: engine {e['moves'][m]} ref {r}")
    with torch.no_grad():
        hl = pairwise(policy.hidden(torch.from_numpy(p_idx), torch.tensor([0, len(p_idx)])))
        w_eff, b_eff = policy.effective_out()
        bk_t = torch.from_numpy(buckets)
        fl = ((w_eff[bk_t] * hl).sum(dim=1) + b_eff[bk_t]).numpy()
    max_logit_float = max(max_logit_float, float(np.abs(fl - np.array([e["moves"][m] for m in moves])).max()))

os.remove(vpath)
os.remove(ppath)
print(f"test_net_roundtrip (legacy FS5/MB3): {len(sfens)} positions, qb={qb}, engine vs integer reference: "
      f"wdl {max_wdl:.2e} logit {max_logit:.2e}; engine vs float model: wdl {max_wdl_float:.3e} "
      f"logit {max_logit_float:.3e}; {'FAILED' if fails else 'ok'}")

# --- Second round-trip: FS6 INT8 residual ValueNet + MB4 2-layer INT8 PolicyNet ---
torch.manual_seed(17)
value6 = ValueNet(256, factorise=True, use_mlh=True, l2=64, use_l2_skip=True,
                  int8_trunk=True, num_res_blocks=2, qat=True).eval()
with torch.no_grad():
    value6.p.weight.uniform_(-0.05, 0.05)
    value6.kp.weight.uniform_(-0.05, 0.05)
    value6.kp.weight[-1].zero_()
    value6.pst.weight.uniform_(-0.4, 0.4)
    value6.l2_shared.weight.uniform_(-0.4, 0.4)
    value6.l2_delta_w.uniform_(-0.15, 0.15)
    value6.l2_delta_b.uniform_(-0.2, 0.2)
    for blk in value6.res_blocks:
        blk.w1_shared.weight.uniform_(-0.3, 0.3)
        blk.w1_delta_w.uniform_(-0.1, 0.1)
        blk.w2_shared.weight.uniform_(-0.2, 0.2)
        blk.w2_delta_w.uniform_(-0.08, 0.08)
    value6.l4_delta_w.uniform_(-0.2, 0.2)
    value6.l2_skip_shared.weight.uniform_(-0.2, 0.2)
    value6.l2_skip_delta_w.uniform_(-0.1, 0.1)
    value6.mlh_delta_w.uniform_(-0.1, 0.1)

policy4 = PolicyNet(512, see=True, factorise=True, h1=128, h2=64,
                    use_move_feats=True, qat=True).eval()
with torch.no_grad():
    policy4.h1_lin.weight.uniform_(-0.3, 0.3)
    policy4.h2_lin.weight.uniform_(-0.3, 0.3)
    policy4.out_w.weight.uniform_(-0.15, 0.15)
    policy4.out_b.weight.uniform_(-0.4, 0.4)
    policy4.base_out_b.weight.uniform_(-0.4, 0.4)
    policy4.mv_head.weight.uniform_(-0.3, 0.3)
    policy4.mv_head.bias.uniform_(-0.3, 0.3)

value6.clip_weights()
policy4.clip_weights()

v6path = os.path.join(args.tmp, "jhbr5_rt_value_fs6.nn")
p4path = os.path.join(args.tmp, "jhbr5_rt_policy_mb4.nn")
qb6 = export_value(value6, v6path, sfens)
export_policy(policy4, p4path)
tv6 = quantize_value(value6, qb6)
tp4 = quantize_policy(policy4)

out6 = subprocess.run([args.eval, v6path, p4path, args.sfens], capture_output=True, text=True, check=True).stdout
engine6 = {}
cur = None
for line in out6.splitlines():
    tag = line.split()[0]
    if tag == "S":
        cur = line[2:]
        engine6[cur] = {"moves": {}}
    elif tag == "W":
        engine6[cur]["wdl"] = np.array([float(x) for x in line.split()[1:]], dtype=np.float32)
    elif tag == "M":
        _, usi, logit = line.split()
        engine6[cur]["moves"][usi] = float(logit)

max_wdl6, max_logit6, max_wdl6_qat, max_logit6_qat = 0.0, 0.0, 0.0, 0.0
for sfen in sfens:
    e = engine6[sfen]
    a_us, a_them, b, b_slots, v_bucket = jhbr5.value_features(sfen)
    ref_wdl, _ = value_forward_q(tv6, qb6, a_us, a_them, b, b_slots, v_bucket)
    d = float(np.abs(ref_wdl - e["wdl"]).max())
    max_wdl6 = max(max_wdl6, d)
    if d > 2e-5:
        fails += 1
        print(f"FAIL fs6 wdl {sfen}: engine {e['wdl']} ref {ref_wdl}")
    with torch.no_grad():
        batch = {"a_us_idx": torch.from_numpy(a_us), "a_us_off": torch.tensor([0, len(a_us)]),
                 "a_them_idx": torch.from_numpy(a_them), "a_them_off": torch.tensor([0, len(a_them)]),
                 "b_idx": torch.from_numpy(b), "b_off": torch.tensor([0, len(b)]),
                 "b_slot_idx": torch.from_numpy(b_slots), "b_slot_off": torch.tensor([0, len(b_slots)]),
                 "v_bucket": torch.tensor([v_bucket], dtype=torch.long)}
        fl = torch.softmax(value6(batch), dim=1)[0].numpy()
    max_wdl6_qat = max(max_wdl6_qat, float(np.abs(fl - e["wdl"]).max()))

    moves = jhbr5.legal_moves(sfen)
    buckets = np.array([jhbr5.move_bucket(sfen, m, True) for m in moves], dtype=np.int64)
    masks = jhbr5.move_tactical_masks(sfen, moves)
    p_idx = jhbr5.policy_features(sfen)
    ref_logits = policy_forward_q(tp4, p_idx, buckets, tact_masks=masks)
    for m, r in zip(moves, ref_logits):
        d = abs(float(r) - e["moves"][m])
        max_logit6 = max(max_logit6, d)
        if d > 2e-4:
            fails += 1
            print(f"FAIL mb4 logit {sfen} {m}: engine {e['moves'][m]} ref {r}")
    with torch.no_grad():
        pbatch = {
            "p_idx": torch.from_numpy(p_idx), "p_off": torch.tensor([0, len(p_idx)]),
            "mv_bucket": torch.from_numpy(buckets),
            "mv_seg": torch.zeros(len(moves), dtype=torch.long),
            "mv_tact_mask": torch.from_numpy(masks),
        }
        fl, _ = policy4(pbatch)
        fl = fl.numpy()
    max_logit6_qat = max(max_logit6_qat, float(np.abs(fl - np.array([e["moves"][m] for m in moves])).max()))

os.remove(v6path)
os.remove(p4path)
print(f"test_net_roundtrip (FS6/MB4): {len(sfens)} positions, qb={qb6}, engine vs integer reference: "
      f"wdl {max_wdl6:.2e} logit {max_logit6:.2e}; engine vs QAT model: wdl {max_wdl6_qat:.3e} "
      f"logit {max_logit6_qat:.3e}; {'FAILED' if fails else 'ok'}")

# --- Third round-trip: FS7 81-square Spatial Token-Mixer ValueNet ---
torch.manual_seed(29)
value7 = FS7SpatialValueNet(l1=256, sparse_dim=64, sp_channels=48, sp_blocks=3,
                            fuse_h=64, factorise=True, use_mlh=True, qat=True).eval()
with torch.no_grad():
    value7.p.weight.uniform_(-0.05, 0.05)
    value7.kp.weight.uniform_(-0.05, 0.05)
    value7.kp.weight[-1].zero_()
    value7.pst.weight.uniform_(-0.4, 0.4)
    value7.sp_proj_shared.weight.uniform_(-0.3, 0.3)
    value7.sp_proj_delta_w.uniform_(-0.1, 0.1)
    value7.sp_proj_delta_b.uniform_(-0.2, 0.2)
    value7.sq_emb.weight.uniform_(-0.2, 0.6)
    value7.pos_emb.uniform_(-0.1, 0.1)
    value7.hand_emb.weight.uniform_(-0.05, 0.05)
    value7.ctx_emb.weight.uniform_(-0.02, 0.02)
    for blk in value7.blocks:
        blk.tok_lin.weight.uniform_(-0.15, 0.15)
        blk.tok_lin.bias.uniform_(-0.05, 0.05)
        blk.dw_conv.weight.uniform_(-0.2, 0.2)
        blk.dw_conv.bias.uniform_(-0.05, 0.05)
        blk.ch1.weight.uniform_(-0.25, 0.25)
        blk.ch1.bias.uniform_(-0.1, 0.1)
        blk.ch2.weight.uniform_(-0.2, 0.2)
        blk.ch2.bias.uniform_(-0.05, 0.05)
    value7.fuse_shared.weight.uniform_(-0.25, 0.25)
    value7.fuse_delta_w.uniform_(-0.08, 0.08)
    value7.l4_delta_w.uniform_(-0.2, 0.2)
    value7.skip_shared.weight.uniform_(-0.2, 0.2)
    value7.skip_delta_w.uniform_(-0.1, 0.1)
    value7.mlh_delta_w.uniform_(-0.1, 0.1)
value7.clip_weights()

v7path = os.path.join(args.tmp, "jhbr5_rt_value_fs7.nn")
p7path = os.path.join(args.tmp, "jhbr5_rt_policy_fs7.nn")
qb7 = export_value(value7, v7path, sfens)
export_policy(policy, p7path)
tv7 = quantize_value(value7, qb7)

out7 = subprocess.run([args.eval, v7path, p7path, args.sfens], capture_output=True, text=True, check=True).stdout
engine7 = {}
cur = None
for line in out7.splitlines():
    tag = line.split()[0]
    if tag == "S":
        cur = line[2:]
        engine7[cur] = {}
    elif tag == "W":
        engine7[cur]["wdl"] = np.array([float(x) for x in line.split()[1:]], dtype=np.float32)

max_wdl7, max_wdl7_qat = 0.0, 0.0
for sfen in sfens:
    e = engine7[sfen]
    a_us, a_them, b, b_slots, v_bucket = jhbr5.value_features(sfen)
    p_idx = jhbr5.policy_features(sfen)
    ref_wdl, _ = value_forward_q(tv7, qb7, a_us, a_them, b, b_slots, v_bucket, p_idx=p_idx)
    d = float(np.abs(ref_wdl - e["wdl"]).max())
    max_wdl7 = max(max_wdl7, d)
    if d > 2e-5:
        fails += 1
        print(f"FAIL fs7 wdl {sfen}: engine {e['wdl']} ref {ref_wdl}")
    with torch.no_grad():
        batch = {"a_us_idx": torch.from_numpy(a_us), "a_us_off": torch.tensor([0, len(a_us)]),
                 "a_them_idx": torch.from_numpy(a_them), "a_them_off": torch.tensor([0, len(a_them)]),
                 "b_idx": torch.from_numpy(b), "b_off": torch.tensor([0, len(b)]),
                 "b_slot_idx": torch.from_numpy(b_slots), "b_slot_off": torch.tensor([0, len(b_slots)]),
                 "p_idx": torch.from_numpy(p_idx), "p_off": torch.tensor([0, len(p_idx)]),
                 "v_bucket": torch.tensor([v_bucket], dtype=torch.long)}
        fl = torch.softmax(value7(batch), dim=1)[0].numpy()
    max_wdl7_qat = max(max_wdl7_qat, float(np.abs(fl - e["wdl"]).max()))

os.remove(v7path)
os.remove(p7path)
print(f"test_net_roundtrip (FS7 spatial): {len(sfens)} positions, qb={qb7}, engine vs integer reference: "
      f"wdl {max_wdl7:.2e}; engine vs QAT model: wdl {max_wdl7_qat:.3e}; {'FAILED' if fails else 'ok'}")
sys.exit(1 if fails else 0)
