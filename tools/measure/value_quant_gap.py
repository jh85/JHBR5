#!/usr/bin/env python3
"""Value-net quantisation gap: float checkpoint vs the engine's integer forward
(the NumPy reference that test_net_roundtrip proves equals the C++ evaluator).

  PYTHONPATH=/workspace/JHBR5/build python value_quant_gap.py <ckpt.pt> [n_records]

Works for v1 and v3 value checkpoints (arch read from the checkpoint). Reports
the calibrated qb and mean / p95 of max |WDL diff| over n val records.
"""
import glob
import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/JHBR5/train")
import jhbr5  # noqa: E402
from export import DEFAULT_CALIB, load_checkpoint  # noqa: E402
from quantized import (calibrate_qb, calibrate_qb_v3, quantize_value, quantize_value_v3,  # noqa: E402
                       value_forward_q, value_forward_q_v3)

path = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 512
VAL = sorted(glob.glob("/workspace/data/val/*.rec"))[:1]

ck, model = load_checkpoint(path)
v3 = ck.get("arch", "v1") == "v3"
if ck.get("arch", "v1") not in ("v1", "v3") or ck["net"] != "value":
    sys.exit("v1/v3 value checkpoints only")
fn = ck.get("stack_fn", 1)
feats = [jhbr5.value_features(s, arch=3 if v3 else 1, stack_fn=fn) for s in DEFAULT_CALIB]
qb = (calibrate_qb_v3 if v3 else calibrate_qb)(model, feats)
tq = (quantize_value_v3 if v3 else quantize_value)(model, qb)
r = jhbr5.BatchReader(VAL, N, 1000, 1, False, True, False, False, 3 if v3 else 1, fn)
b = r.next()
n = b["n"]
diffs = []
with torch.no_grad():
    tb = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    fwdl_all = torch.softmax(model(tb), dim=1).numpy()
    for i in range(n):
        au = b["a_us_idx"][b["a_us_off"][i]:b["a_us_off"][i + 1]]
        at = b["a_them_idx"][b["a_them_off"][i]:b["a_them_off"][i + 1]]
        bi = b["b_idx"][b["b_off"][i]:b["b_off"][i + 1]]
        if v3:
            qwdl, _ = value_forward_q_v3(tq, qb, au, at, bi, int(b["stack"][i]))
        else:
            qwdl, _ = value_forward_q(tq, qb, au, at, bi)
        diffs.append(float(np.abs(fwdl_all[i] - qwdl).max()))
print(f"{path}: arch={ck.get('arch', 'v1')} qb={qb} n={n} WDL max|diff| mean {np.mean(diffs):.5f} "
      f"p95 {np.percentile(diffs, 95):.5f}")
