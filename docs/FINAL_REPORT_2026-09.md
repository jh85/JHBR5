# JHBR5 — September 2026 rental: final report

Goal: make JHBR5 stronger than its 3252 floodgate rating.
**Result: the user measured ~3350-3400 on floodgate (+100-150 Elo).** Two
independent, separately measured wins:

| change | measured effect | status |
|---|---|---|
| `LeafMateDepth` 5 -> 3 (per-leaf mate probe) | +144 Elo @1 s/move, +107 @3 s, +65 @10 s | engine default (commit `f8439d1`); floodgate config updated by the user |
| v1x nets (v1 architecture, 1.2M-step budget, full data bank) | value-only +43, pair +37 @1 s, +75 @3 s — all SPRT-accepted | promoted to `runs/selfplay/nets/best/` (old pair kept as `*.bak_3252`) |

Everything below is what we measured getting there; the negative results are the
bulk of it and are the reason the two wins were found.

## 1. What the engine actually is, in numbers

- MCTS (PUCT, JHBR3 lineage) with CPU NNUE value + policy nets.
- ~280k nps at 4 threads with `LeafMateDepth=3` (~86-90k with depth 5).
- Per node: ~0.40 value evals (the 64 MB eval cache serves ~50% of nodes) and
  ~0.61 policy expansions.
- gprof (single thread, real nets): `UpdateRows` 33.6%, policy readout 10.9%,
  `SelectPuctChild` 9.9%, and **13.3% in `SeeGe`/`AttackersTo`/`IsSquareAttacked`/
  `MoveBucket`** — one static exchange evaluation per legal move per expansion,
  purely to choose the policy bucket.
- **A doubling of nodes is worth ~+212 Elo at 20k->40k and ~+256 at 5k->10k**
  (self-play, so inflated, but the scale stands). The engine is search-limited.
- Suisho11 on the same box, 4 threads, 3 s/move: **3.16M nps**, depth 27. That is
  ~11x our node throughput and explains most of the 4100-vs-3300 gap without any
  need to claim "alpha-beta beats MCTS": a cheap NNUE eval pairs with millions of
  nps, a strong expensive net pairs with MCTS. JHBR5 sits between the two.

## 2. Accepted

- **`LeafMateDepth=3`** (above). Depth 5 costs ~3.2x nps for mates that the tree
  search or the root mate solver (`RootMateDepth 7`) mostly finds anyway; depth 2
  (-26) and depth 1 (~0) are no better than 3, and `LeafMateMode=off` is -76.
- **v1x nets** (above). The value net carried the gain, as M2 predicted.

## 3. Rejected or parity (all SPRT-gated against the incumbent pair)

| candidate | outcome |
|---|---|
| v2 architecture (king buckets, full-width SCReLU, residual/phase head), 2 rounds incl. 3x budget | value +8 tie; pair -45 @20k, rejected |
| v3 layer stacks, 9 heads, two selectors (Suisho k3k3 and a hand-count one) | 46-51% @5k, ~49% @20k — parity, parked |
| v4 reduced threat features (-41% active rows) | 43.4% @1 s — rejected |
| policy without SEE-doubled buckets (removes the 13% bucket cost, +7% nps) | 48.9% @1 s |
| value l1 512 (-27% µs/eval) | 51.3% @1 s, 50.6% @3 s — parity |
| value l1 2048 (+4% nps cost) | 43.5% — rejected |
| policy l1 2048 (-38% µs/expansion) | 45.0% @1 s, 47.0% @3 s |
| policy at the full 1.2M steps (best val of the project, 1.8665) | +8.4 Elo [-6.8, +23.8] over 720 pairs — not promotable |
| `ExpandThreshold` 3/4/6 (deferred expansion, +34/+55/+73% nps) | 47.9% / 44.0% / 38.5% — worse the higher it goes |
| staged policy readout (partial dot + exact top-k) | no nps gain at all; reverted |
| transparent huge pages for the weight tables | -9% µs/eval in bench, but +1.5% engine nps and 48.8% in the gate; kept, not a win |
| `EvalCacheMB` 512 vs 64 | 47.5% — 64 MB suffices (50% hit rate) |
| `UsePolicyTemperature` | 43.1% — rejected |
| `UseButterfly` | +49 @5k, +51 @20k, +32 @40k, ~0 timed — a low-node-only gain; keep off |
| `CInit` 1.0 / 1.6, `FpuReduction` 0.20 / 0.35 | rejected / undecided |

## 4. Method lessons (the expensive ones)

1. **Validation loss cannot see these differences.** Every v1-family value net
   lands at 0.573-0.577 because game-outcome noise dominates. The metric that
   worked is **M2**: error against held-out Suisho11 100k-node scores
   (`data/teacher_out/val_value`, `runs/v3/m2_eval.py`). It ranked sup1 < sup2 <
   v1x in the same order as the gates. It is necessary but not sufficient: v2,
   v3 and v4 all improved M2 slightly and gated at parity, so only a gap of the
   size v1x showed (ce 0.719 -> 0.710, mse 0.0168 -> 0.0140) predicted a real win.
2. **Measure speed in the engine, never in a microbenchmark.** `bench_nnue` walks
   random positions and overstates memory-bound costs; the search has strong
   locality. Value l1 512 was -27% µs/eval in bench and +0.3% nps in the engine.
   Use `runs/diag/nps_probe.py` and the engine's own `bench`.
3. **Fixed-node gates mislead for anything that changes speed.** Butterfly gained
   ~+50 Elo at 5k and 20k nodes and nothing on the clock. Gate speed trades with
   `--byoyomi-ms`.
4. **Long-clock gates need care**: cap workers, not `TreeMemoryMB` — a tree cap
   truncates the search and silently removes the effect under test (that error
   produced a -20 Elo reading for a change that is +65).
5. **Cheap, non-obvious wins live in untested defaults.** The two biggest levers
   we found were a search option that had never been SPRT'd and a training budget
   that had never been run to completion.
6. **v2's phase head was a no-op** (material is conserved in shogi, so every
   position landed in one bucket) — verify that a conditioning feature actually
   varies on real data before building on it.

## 5. What we would do next

1. Re-run the flywheel with the promoted pair and retrain: every net that helped
   came from more budget on better labels, and the data is now generated by a
   ~100 Elo stronger engine.
2. A policy net trained for the full 1.2M steps is worth ~+8 Elo (un-resolved at
   720 pairs); if a larger gate confirms it, promote it — it is free at run time.
3. Engine speed is the biggest structural lever (~+200 Elo per doubling), but the
   easy parts are gone: what remains is incremental threat-feature updates,
   batched leaf evaluation, or a GPU net (i.e. JHBR3's design with better nets).
4. Do not revisit: v2/v3/v4 feature or head changes, net width in either
   direction, deferred expansion, huge pages, the evaluation cache size.

## 6. Where things are

- Nets in play: `runs/selfplay/nets/best/{value,policy}.nn` = v1x
  (md5 `19ab2edc47219c739ce6c4544edec1d7` / `f518a8375823ab3f8758090e6cd55277`).
- Engine: branch `nnue-v3` (v3 and v4 code, the `LeafMateDepth` default, huge
  pages, `ExpandThreshold`, the measurement build flag). All 24 ctest pass.
- Docs: `JHBR5/docs/NNUE_V{2,3,4}_DESIGN.md`, `NNUE_V2_POSTMORTEM.md`,
  `CHANGELOG.md`; live state and recipes in `/workspace/HANDOFF.md`.
- Gate data: `runs/diag/` (one directory per gate, `sprt.json` per gate).
