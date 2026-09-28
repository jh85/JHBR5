#!/usr/bin/env python3
"""Policy quality vs the teacher's MultiPV-8 distribution on a holdout.
  top1  : our argmax == teacher argmax
  top3  : teacher argmax within our top 3
  ce    : cross-entropy vs the teacher distribution (what training optimises)
  ent   : entropy of our distribution (sharpness), in nats
"""
import sys, glob, numpy as np, torch
sys.path.insert(0, "/workspace/JHBR5/train")
import jhbr5
from export import load_checkpoint
from model import segment_log_softmax

shards = sorted(glob.glob("/workspace/data/teacher_out/val_policy/*.rec"))[:2]
for path in sys.argv[1:]:
    ck, model = load_checkpoint(path)
    model.eval()
    see = ck.get("see", True)
    r = jhbr5.BatchReader(shards, 8192, 20000, 99, True, see, False, False, 1)
    b = r.next()
    n = b["n"]
    t = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    t["mv_seg"] = torch.repeat_interleave(torch.arange(n), torch.from_numpy(b["n_moves"]).long())
    with torch.no_grad():
        logits, seg = model(t)
        logp = segment_log_softmax(logits, seg, n)
    off = b["mv_off"]
    visits = b["mv_visits"]
    top1 = top3 = ce = ent = cnt = 0
    for i in range(n):
        s, e = off[i], off[i + 1]
        v = visits[s:e]
        if v.sum() <= 0:
            continue
        p = np.exp(logp[s:e].numpy())
        tgt = v / v.sum()
        k = int(np.argmax(v))
        order = np.argsort(-p)
        top1 += int(order[0] == k)
        top3 += int(k in order[:3])
        ce += float(-(tgt * np.log(np.maximum(p, 1e-12))).sum())
        ent += float(-(p * np.log(np.maximum(p, 1e-12))).sum())
        cnt += 1
    print(f"{path.split('/')[-3]:12s} see={see} n={cnt}  top1 {100*top1/cnt:5.1f}%  "
          f"top3 {100*top3/cnt:5.1f}%  ce {ce/cnt:.4f}  our-entropy {ent/cnt:.3f} nats "
          f"(= spread over {np.exp(ent/cnt):.1f} moves)")
