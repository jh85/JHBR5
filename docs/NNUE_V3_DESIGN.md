# NNUE v3 architecture — layer-stack value head (implementation contract)

Status: requested by the user (2026-09-19, "create our V3 NNUE model").
v1 and v2 remain fully supported; v3 is selected at load time by
`NetHeader.version == 3`. Value net only — the policy net is unchanged (v1).

## Why (short)

- v2 (more expressive features, speed kept the same) failed; feature
  expressiveness was not the constraint (`NNUE_V2_POSTMORTEM.md`).
- Value fidelity is what matters at deeper search (20k+ nodes), and v1's
  value head is one tiny head (1536 → 16 → 32 → 3) shared by every kind of
  position: castled middlegames, attacks, entering-king play, endgames.
- The teacher, Suisho11 (`SFNN_halfka2_1024_7_64_k3k3`), uses **9 layer
  stacks** selected by both kings' rank bands (YaneuraOu
  `king3_by_king3_bucket`). Stockfish uses the same idea (bucketed by piece
  count).
- A layer stack costs ~0 NPS: only the selected head runs, the accumulator /
  Finny tables are untouched (the feature transformer dominates eval cost —
  HANDOFF §4a).

v3 therefore changes **only the head** — lesson from v2: isolate variables.

## Invariants

- v1/v2 nets load and evaluate bit-identically; `--arch v1` default everywhere.
- v1/v2 `feature_set_id()` / `bucket_table_id()` unchanged (v3 reuses the v1
  feature set id: its inputs ARE the v1 inputs).
- Stack selection lives in C++ only (`StackBucket`), exposed through pyext.
- Scalar and AVX2 paths bit-identical; all ctest tests pass.

## 1. Inputs — identical to v1

Group A (81 king squares × 2344 slots, Finny-cached, training factorisers
folded at export), group B (absolute slots + threat pairs, from scratch),
pairwise-multiplied activation (3·l1/2), PST skip. Nothing changes.

## 2. Stack selection (C++, `nnue/features.{h,cc}`)

`kStacks = 9`; two selectors, chosen per net by the header's `stack_fn`:
`kStackFnK3K3 = 1` (below) and `kStackFnHand9 = 2`
(`min(pieces in both hands / 2, 8)`, added after measuring that k3k3 puts
70–96% of real positions into stack 8).

```
own = KingFrameSq(board, stm) % 9          // stm king rank in the stm frame; own home rank = 8
opp = 8 - FrameSq(stm, king(~stm)) % 9     // opponent king rank, mirrored; its home rank = 8
StackBucket = (own / 3) * 3 + opp / 3      // 8 = both kings in their home camps
```

Exactly Suisho11/YaneuraOu's `king3_by_king3_bucket` (rank 0 is BLACK's far
rank in both codebases). Kingless (test) positions use frame square 0 for a
missing king. The bucket is stm-relative, so it is invariant under
`ShogiBoard::Flipped()`.

## 3. Value head v3

For stack `s = StackBucket(board)`:

```
act  = cat(pairwise(acc_us), pairwise(acc_them), pairwise(acc_b))     // v1, int16, 3·l1/2
x    = (l2_w[s] · act / QA² + l2_b[s]) / qb                           // [l2], i16×i16 → i32
y    = l3_w[s] @ screlu(x) + l3_b[s]                                   // [l3], f32
z    = l4_w[s] @ screlu(y) + l4_b[s] + pst[active_b]/Q_PST             // [3]
softmax(z) → WDL
```

`l2`, `l3` are header parameters (v3 accepts `l2 ∈ {16, 32, 64}`,
`l3 ∈ {16, 32, 64}`); `n_stacks = 9`, `stack_fn = 1` (k3k3).

Tensors (value v3):

| name | dtype | shape |
|---|---|---|
| a_w, a_b, b_w, b_b, pst | as v1 | as v1 |
| l2_w | i16 | [n_stacks·l2, 3·l1/2] |
| l2_b | i16 | [n_stacks·l2] |
| l3_w | f32 | [n_stacks, l3, l2] |
| l3_b | f32 | [n_stacks, l3] |
| l4_w | f32 | [n_stacks, 3, l3] |
| l4_b | f32 | [n_stacks, 3] |

One `qb` for all stacks (calibrated over every L2 row).

## 4. File format

`version = 3`, `kind = 1`, `feature_set_id = FeatureSetId()` (v1),
`n_phase = 0`, new header fields `uint16_t n_stacks` and `uint16_t stack_fn`
taken from the reserved area (v1/v2 files have zeros there; header size stays
256 B). Loader: `l1 % 256 == 0`, l2/l3 as above, `qa == 128`,
`q_pst == 256`, `n_stacks == 9`, `stack_fn ∈ {1, 2}`.

## 5. Training

- `ValueNetV3(l1, l2, l3)` in `train/model.py`: v1 feature transformer
  (factorisers included), stacked head. Efficient form: L2 is one
  `Linear(3·l1/2, 9·l2)` whose outputs are gathered per sample; L3/L4 are
  computed for all stacks on the gathered input and gathered again (no
  per-sample weight gathers).
- **All stacks start identical** (copies of one initialisation), so rare
  buckets start as a sensible generic head.
- `BatchReader(arch=3)`: v1 features + `stack` (int32 [n]).
- `train.py --arch v3 --v3-l2 N --v3-l3 N`; checkpoints store `arch`, `l2`, `l3`.
- `export.py`: `export_value_v3` → `write_net(version=3, n_stacks=9, stack_fn=1)`.
- `quantized.py`: `quantize_value_v3`, `value_forward_q_v3`, `calibrate_qb_v3`.

## 6. Tests

- features: StackBucket range, flip invariance, the start position is bucket 8,
  plus hand-checked cases.
- net: random v3 net — scalar vs AVX2 identical, Finny == fresh along random
  walks, determinism, v1/v2/v3 coexistence.
- roundtrip: PyTorch v3 → export → engine vs the integer reference.
- train smoke: v3 synthetic run → export → engine loads.
- v1/v2 feature/bucket ids recorded before and after.

## 7. Experiment plan (first round)

Both from scratch on the **exact sup2 recipe and shard mix** (400k steps), so
the only difference vs the 3252 value net is the head:

As run (changed from the first draft's L2-width variant once the k3k3 skew
was measured; L2 32 also costs +25% value-eval time):

| run | head | selector | GPU |
|---|---|---|---|
| v3h | 9 stacks × (16, 32) | hand9 | cuda:0 |
| v3k | 9 stacks × (16, 32) | k3k3 | cuda:1 |

Judge by: val loss (same val set), **M2** (error vs held-out Suisho11
100k-node scores, `data/teacher_out/val_value`), then value-only gates vs the
3252 pair at 5k and 20k nodes (and timed, if time allows). Measure NPS for any
candidate.

## 8. Round-1 results (2026-09-19) — v3 parked at parity

Both runs used the exact sup2 recipe: same 280 shards, seed and 400k steps. The
sup2 value net (the 3252 value net) is therefore the v1 control.

| net | val loss | M2 ce_score | M2 mse_ev | gate @5k (400 pairs) | gate @20k (400 pairs) |
|---|---|---|---|---|---|
| sup2 (v1, control) | 0.5751 | 0.71891 | 0.01681 | — | — |
| v3h (hand9) | 0.5756 | 0.71545 | 0.01672 | 46.3% (≈ −26) | 49.4% (≈ −4) |
| v3k (k3k3) | 0.5749 | 0.71537 | 0.01667 | 51.1% (≈ +8) | 49.3% (≈ −5) |

Gates are value-only: B = v3 value + 3252 policy, A = the 3252 pair, SPRT
[0, 10]. All four were undecided at 400 pairs, and none shows a gain.

- Layer stacks fit the deep teacher a little better (M2 −0.0035, about the
  sup1→sup2 step), but that doesn't turn into playing strength. v2's value
  net showed the same pattern. A small M2 gain doesn't predict gate results.
- Quantization is fine: mean WDL max|diff| is 0.0096 (v3h) and 0.0093 (v3k),
  vs 0.0088 for sup2.
- Cost: 3–4% more value-eval time. M1 later measured about +200 Elo per node
  doubling, so this costs a few Elo in timed play.
- k3k3 puts 70–96% of positions into one stack. hand9 is balanced. Neither
  selector mattered.

**Verdict:** v3 is kept in the repo (header-version dispatch, v1 unaffected)
but not promoted. The same day's search measurements explain why net work
now has low leverage. `LeafMateDepth` 5 → 3 is worth +107 to +144 Elo timed,
and with it the nets are about 85–90% of per-node cost. So speed (smaller or
faster nets) is the better lever. See HANDOFF §4b.
