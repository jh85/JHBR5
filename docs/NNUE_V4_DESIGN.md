# NNUE v4 — reduced group B (threat) features

Status: implemented 2026-09-21, round-1 training in flight. v1/v2/v3 unchanged;
v4 is selected at load time by `NetHeader.version == 4`. Value net only.

## Why

Measured, in the engine (not bench_nnue — see HANDOFF §4b):

- A node doubling is worth ~+200 Elo (`runs/diag/m1_*`), so NPS matters.
- Skipping group B entirely is **+12.5% NPS** (engine `bench`, 4 threads:
  126k -> 142k), while halving the *width* of the rows (value l1 512) gains
  **+0.3%**: the cost is the NUMBER of random row fetches per eval, not their
  width. Group B contributes ~86 of ~96 active rows per position.
- So the way to make the value net cheaper is to make group B contain fewer
  active features.

## 1. Mapping (C++, `nnue/features.cc: GroupB4Features`)

v1 group B = absolute slots (stm frame) + threat pairs over **every** attacked
occupied square, with class = `(target owner != stm ? 8 : 0) + ThreatClass(tid)`
(16 classes).

v4 group B = the same absolute slots, then threat pairs **only for targets of
the opposite colour to the attacker** (v1 also encoded attacks on one's own
pieces, i.e. defences). The target's owner is then implied, so the class is just
the target's type class:

```
index = kNumSlots + ((owner * kPairsPerOwner + pair(tid, own_from, own_to))
                     * kThreatClasses4 + ThreatClass(target_tid))
kThreatClasses4 = 8, kGroupB4Inputs = kNumSlots + 2*kPairsPerOwner*8 = 133,992
```

Everything else is v1: group A (81 king squares, finny-cached, factorisers folded
at export), pairwise activation, L2 16 / L3 32 / L4 3 head, PST skip over the
group B features, `qa`/`q_pst`, quantisation and export code.

Measured active rows per position (39,281 test positions): **v1 85.7 -> v4 50.9**
(−41%).

## 2. File format and ids

`version = 4`, `kind = 1`, `feature_set_id = FeatureSetIdV4()` (FNV over
"JHBR5-FS4" and the v4 dims), v1-shaped header otherwise. Loader checks the v1
dimensions plus the v4 group B/PST tensor rows. v1/v2/v3 ids unchanged.

## 3. Training

`train.py --arch v4` (value only) uses `ValueNetV4` = v1 with
`SparseGroup(GROUP_B4_INPUTS)` and a matching PST embedding; quantisation,
QB calibration and the integer reference are the v1 functions unchanged (only
the table row counts differ). `BatchReader(arch=4)` emits v4 group B indices.
`export.py` writes `version=4`.

## 4. Tests

features: v4 range, flip invariance, never more active rows than v1, plus the
average printed per run; net: random v4 net scalar vs AVX2, finny == fresh,
determinism, v1/v4 coexistence; roundtrip: PyTorch v4 -> export -> engine vs the
integer reference; train smoke: v4 run -> export -> engine loads.

## 5. Round 1

`runs/speed3/v4value` — the sup2 recipe and shards (280), 400k steps, so the
sup2 value net is the control. Judge by: M2 (held-out Suisho11 scores), an
in-engine NPS measurement **on a quiet machine**, then timed gates (1 s and
3 s per move) with `LeafMateDepth=3` on both sides. Promote only on an SPRT
accept; the expected speed gain is single-digit percent, so the net must not
lose measurable evaluation quality.
