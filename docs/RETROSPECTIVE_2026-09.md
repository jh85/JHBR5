# JHBR5 — September 2026 rental retrospective

Written 2026-09-28 at the end of the rental. Audience: the user and whoever (or
whatever) picks this project up next. Companion documents:
`/workspace/runs/FINAL_REPORT_2026-09.md` (condensed results),
`/workspace/HANDOFF.md` (live state and recipes), `NNUE_V2_POSTMORTEM.md`,
`NNUE_V{2,3,4}_DESIGN.md`.

Everything below is labelled **measured** or **inferred**. Elo numbers from our
own gates are *self-play* Elo (the same engine on both sides, one option or one
net changed), which systematically exaggerates what the same change is worth
against a mixed field like floodgate. Treat our numbers as upper bounds and the
floodgate rating as ground truth.

---

## 1. Outcome

| | before | after |
|---|---|---|
| floodgate rating | 3252 | **~3350–3400** (user-measured) |

Two independent, separately gated wins:

1. **`LeafMateDepth` 5 → 3** — the per-leaf shallow mate probe. Measured +144 Elo
   at 1 s/move, +107 at 3 s, +65 at 10 s (191 pairs). Now the engine default
   (commit `f8439d1`).
2. **The v1x nets** — the *existing* v1 architecture trained with a 1.2M-step
   budget on the full data bank. Value-only +43, pair +37 at 1 s, +75 at 3 s, all
   SPRT-accepted. Promoted to `runs/selfplay/nets/best/`
   (`19ab2edc47219c739ce6c4544edec1d7` value, `f518a8375823ab3f8758090e6cd55277`
   policy); the old pair is kept as `*.bak_3252`.

Neither win came from a new architecture. Both came from testing something that
had never been tested: a default nobody had SPRT'd, and a training run nobody had
finished.

---

## 2. What we did, in order

1. Read the state, found all background jobs dead, and re-derived the plan from
   the project's own evidence rather than the written plan.
2. Built the measurement tools that were missing (§3) before changing anything.
3. **v3**: implemented layer stacks (the "MoE-like" output bucketing that Suisho11
   and Stockfish use), two selectors, full test coverage. Gated at parity, parked.
4. **Search-option sweep** (`UsePolicyTemperature`, `UseButterfly`, `CInit`,
   `FpuReduction`, `LeafMateDepth`, `LeafMateMode`, `EvalCacheMB`): found the
   `LeafMateDepth` win and confirmed it at 1 s, 3 s and 10 s per move.
5. **Node-scaling measurement (M1)**: a doubling of nodes is worth ~+212 to +256
   Elo here. That reframed the project: the engine is search-limited.
6. **Speed work**: profiled the engine, then tried smaller nets, a wider net,
   deferred expansion, a staged policy readout, huge pages, and a reduced
   threat-feature architecture (**v4**). All parity or worse.
7. **v1x**: resumed the abandoned full-budget training at the user's request,
   with a corrected schedule, and it won.
8. **Round 2**: a wider value net (rejected, −45) and a full-budget policy net
   (+5.3 Elo over 1,920 pairs — real-looking but not promotable).
9. **Thread scaling**: 32 threads beat 6 threads by ~+322 Elo at equal time.

---

## 3. Tools built (reusable; this is the part that generalises)

- **M2 — `/workspace/runs/v3/m2_eval.py`.** Error against held-out Suisho11
  100k-node scores (`data/teacher_out/val_value`, 327,680 positions), reported as
  score cross-entropy and expected-score MSE. **Why it matters:** the ordinary
  validation loss is saturated by game-outcome noise (every v1-family value net
  lands at 0.573–0.577) and cannot rank nets. M2 ranked sup1 < sup2 < v1x in the
  same order as the gates.
  **Limit:** necessary, not sufficient. v2, v3 and v4 all improved M2 slightly and
  gated at parity; only a gap the size of v1x's (ce 0.719 → 0.710, mse 0.0168 →
  0.0140) predicted a real win.
- **`/workspace/runs/diag/nps_probe.py`** — in-engine NPS at fixed nodes, with
  per-option overrides. Replaces `bench_nnue` for any speed decision (§5).
- **`/workspace/runs/diag/gate.sh`** — one-line SPRT gate against the incumbent
  pair: nodes or `t<ms>` byoyomi, `MAX_PAIRS`, `GATE_WORKERS`, `SEED`
  (a fresh seed gives an independent batch that can be pooled).
- **`/workspace/runs/v3/value_quant_gap.py`** — float-vs-integer check for v1/v3
  value nets (`quant_gap.py`'s one-off mode only checks policy nets).
- **`build-prof`** (gprof `-pg`), **`build-nothp`** and
  `-DJHBR5_MEASURE_SKIP_GROUPB` — measurement-only builds.
- Pooling recipe: sum `pentanomial_a_points_0_to_2` across a gate's
  `round_*/summary.json` and feed `tools/sprt.py --pentanomial ... --for-b`.

---

## 4. Complete results

### Accepted

| change | measurement |
|---|---|
| `LeafMateDepth` 3 (was 5) | +144 @1 s (96p), +107 @3 s (96p), +65 [+37,+95] @10 s (191p) |
| v1x nets (1.2M steps, full bank) | value-only +43 (384p, LLR +3.07), pair +37 (400p, +2.95), pair @3 s +75 (240p, +4.05) |
| 32 threads vs 6 (hardware, not a code change) | +322 [+228,+481] @1 s (24p) |

### Rejected or parity

| candidate | result |
|---|---|
| v2 (king buckets, full-width SCReLU, residual/phase head), 2 rounds incl. 3× budget | value +8 tie; pair −45 @20k — rejected |
| v3 layer stacks, 9 heads, two selectors | 46–51% @5k, ~49% @20k — parity |
| v4 reduced threat features (−41% active rows, +4% NPS) | 43.4% @1 s — rejected |
| policy without SEE-doubled buckets (+7% NPS) | 48.9% @1 s |
| value l1 512 (−27% µs/eval) | 51.3% @1 s, 50.6% @3 s — parity |
| value l1 2048 (−4% NPS) | 43.5% — rejected |
| policy l1 2048 (−38% µs/expansion) | 45.0% @1 s, 47.0% @3 s |
| policy at full 1.2M steps (best val of the project, 1.8665) | +5.3 [−3.7,+14.4] over 1,920 pairs |
| `ExpandThreshold` 3 / 4 / 6 (+34 / +55 / +73% NPS) | 47.9% / 44.0% / 38.5% — monotonically worse |
| staged policy readout | no NPS gain at all; reverted |
| transparent huge pages | −9% µs/eval in bench, +1.5% engine NPS, 48.8% in the gate |
| `EvalCacheMB` 512 (vs 64) | 47.5% — 64 MB suffices (~50% hit rate) |
| `UsePolicyTemperature` | 43.1% — rejected |
| `UseButterfly` | +49 @5k, +51 @20k, +32 @40k, ~0 timed — low-node-only; keep off |
| `LeafMateMode=off` (+24% NPS) | 39.2% — rejected; the shallow probe earns its cost |
| `CInit` 1.0 / 1.6, `FpuReduction` 0.20 / 0.35 | rejected / undecided |

**"Parity" means indistinguishable, not equal.** At 200–400 pairs our gates
resolve roughly ±20–25 Elo, so v3, v4 and the half-width value net are only known
not to be *clearly* better or worse.

---

## 5. The engine, measured

**Per-node cost** (engine `bench`, 4 threads, real nets, `LeafMateDepth=3`):
~280k NPS; **0.40 value evaluations per node** (the 64 MB eval cache serves ~50%
of nodes) and **0.61 policy expansions per node**.

**Profile** (gprof, single thread, real nets):

| share | what |
|---|---|
| 33.6% | `simd::UpdateRows` — accumulator row adds (value + policy transformers) |
| 13.3% | `SeeGe` + `AttackersTo` + `IsSquareAttacked` + `MoveBucket` — **one static exchange evaluation per legal move per expansion**, only to pick the policy bucket |
| 10.9% | policy readout (`Logit`) |
| 9.9% | `SelectPuctChild` |
| ~12% | group B threat features (from the skip-build A/B) |
| rest | move generation, mate probe, tree ops, memory stalls |

**Node value:** +212 Elo per doubling at 20k→40k, +256 at 5k→10k (144 pairs each).

**Thread scaling** (2× EPYC 7642, 96 cores):

| threads | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|
| NPS (k) | 79 | 126 | 219 | 372 | 588 | 745 | 860 | 963 |
| efficiency | 100% | 79% | 69% | 59% | 46% | 29% | 17% | 13% |

**Reference point:** Suisho11 on the same box, 4 threads, 3 s/move: **3.16M NPS,
depth 27**. That is ~11× our node throughput.

---

## 6. Why minimax + NNUE beats our MCTS + NNUE

The user's framing is right as an observation, but the cause is not "minimax is
better than MCTS". Three facts, all measured:

1. **Alpha-beta + NNUE runs ~11× more nodes/second than we do** (3.16M vs 280k on
   identical hardware, both CPU-only, 4 threads).
2. **Nodes are worth a lot to us** (+212 per doubling). 11× is ~3.5 doublings,
   which is the same order as the whole 4100-vs-3300 rating gap.
3. **MCTS is not the problem per se.** dlshogi is MCTS and is top-tier, and our own
   JHBR3 (MCTS + GPU ResNet) reached ~3700 versus JHBR5's 3252 — same search
   family, stronger evaluation, much better result.

The coherent way to see it is that each search paradigm has a matching
evaluation cost:

| paradigm | evaluation | throughput | why it works |
|---|---|---|---|
| alpha-beta + NNUE | ~0.1–0.3 µs, updated incrementally (2 features change per move) | millions of nodes/s | modest accuracy per node, compensated by volume |
| MCTS + big net | expensive but far more accurate, plus a policy that prunes | tens of thousands of nodes/s | few nodes, each worth a lot |

**JHBR5 sits between them and gets neither benefit.** Our evaluation costs ~8.5 µs
— roughly 30× an incremental HalfKP-style NNUE — because:

- **nothing is incremental along the search path** (DESIGN §5.2 chose per-leaf
  recomputation with Finny caches, which suits MCTS but forfeits alpha-beta's
  trick);
- **group B threat features** are recomputed from scratch at every node, ~86 of
  ~96 active rows;
- there are **three accumulators** (us, them, threats) instead of two halves;
- and expansion pays **12.5 µs of policy** plus **one SEE per legal move**.

Yet that expensive evaluation is not *strong* enough to buy MCTS's usual trade:
it is a distilled student of Suisho11, so by construction it approximates a
cheaper evaluation rather than surpassing it.

**The structural consequence.** To be competitive in either paradigm, one of two
things has to change:

- **Make the evaluation 10–30× cheaper** — incremental accumulators along
  make/unmake, no threat features, a single scalar output — and then an
  alpha-beta search becomes viable. That is essentially rebuilding toward
  YaneuraOu, and our nets would have to be retrained for the cheaper feature set.
- **Make the evaluation much stronger** — a GPU network, i.e. JHBR3's design with
  the better training pipeline we now have. MCTS then gets its usual payoff.

Everything we tried this month lived *inside* the current trade-off, which is why
the ceiling kept showing up as "parity".

---

## 7. Future directions, ranked

**A. Hardware / threads — measured, immediate.** 32 threads beat 6 by ~+322 Elo
(self-play; expect less on floodgate). Efficiency collapses past ~32 cores, so buy
cores up to ~32 and prefer memory bandwidth over core count. On a big-memory box
set `TreeMemoryMB` generously (8192+) — a small cap silently truncates the search
and once erased a +65 Elo effect in our own testing — and retest `EvalCacheMB`
(512–1024) at the much higher nodes/move.

**B. Re-tune the search at production node counts — cheap, untested.** Every PUCT
test we ran was at 5k nodes or 1 s/move. `CInit`, `CBase`, `FpuReduction`, the
`Pst*` policy-temperature block and time management (`TimeManagement`,
`TimeMaxExtensionPercent`, `MoveOverheadMs`) have never been tuned at hundreds of
thousands of nodes per move, which is where floodgate games actually live.
`tools/run_spsa_tuning.py` exists and is resumable.

**C. More training budget on better labels — the only thing that worked.** v1x =
same architecture, 3× budget, full bank, +38 Elo. Two follow-ons:
  - The flywheel now has a ~100 Elo stronger generator. Regenerate self-play data
    with the promoted pair and retrain. (Caveat: adding self-play data has never
    helped before — sup4/5/6 all failed — so treat as a hypothesis.)
  - **The distillation ceiling is real:** our nets are trained on Suisho11's
    labels, so they approximate Suisho11 and cannot exceed it. Beyond this point
    the value targets have to come from something stronger — deeper Suisho
    searches, our own MCTS visit distributions and root values at high node
    counts, or a stronger teacher.

**D. Gumbel-style search for data generation — contained experiment.** Our datagen
runs at 800 nodes/move, squarely where Gumbel MuZero's sequential-halving root
(with completed-Q values) is demonstrated to beat plain PUCT. It would give
better-calibrated policy targets without touching the play path. Do *not* put it
in the play path first: at 400k+ nodes/move its advantage is unproven, and it
fights our clock-based time management and thread structure.

**E. Engine speed, the hard parts.** The easy speed wins are gone (and most were
mirages — see §8). What remains, in order of payoff per risk:
  1. **incremental threat features** along the descent path (~12% of time, hardest
     correctness risk; the finny-vs-fresh tests would catch bugs);
  2. **eliminating the per-move SEE at expansion** (13.3%) — needs a bucket scheme
     that doesn't require SEE, which means a policy retrain; the naive version
     (`--no-see`) gated 48.9%, so a *better* bucket design is the open question;
  3. **AVX-512 / VNNI kernels** — the AVX-512 path is an unimplemented stub, so
     VNNI hardware currently runs AVX2. Inferred 5–15% NPS (+10–30 Elo): the
     33.6% in `UpdateRows` is int8→int16 row *adds* and largely DRAM-bound, while
     VNNI helps the ~11–14% spent in dot products;
  4. **batched leaf evaluation** (dlshogi-style) — a large change to the search
     loop, and the prerequisite for any GPU evaluation.

**F. The paradigm decisions (§6).** Either a cheap incremental evaluation plus
alpha-beta, or a GPU network plus MCTS. Both are multi-week projects. The GPU path
has the advantage that JHBR3 already proved ~3700 with a weaker training pipeline
than we now have.

---

## 8. Do not repeat

- **v2 / v3 / v4 feature and head redesigns.** Three architectures, all parity or
  worse. Feature expressiveness and head capacity are not the binding constraint.
- **Net width in either direction.** l1 512 (parity), l1 2048 (−45).
- **Deferred expansion.** Monotonically worse with more deferral.
- **Huge pages, bigger eval cache, policy temperature, butterfly (timed),
  `LeafMateMode=off`.** All measured, all dead ends.
- **Judging anything by validation loss.** Use M2 for value nets, and gates for
  everything.
- **Judging speed by `bench_nnue`.** It walks random positions; the search has
  locality. Value l1 512 was −27% µs/eval in the bench and +0.3% NPS in the
  engine. Always use `nps_probe.py` or the engine's `bench`.
- **Fixed-node gates for anything that changes speed.** Butterfly gained ~+50 Elo
  at fixed nodes and nothing on the clock.

---

## 8b. Is NNUE too weak to be an AlphaZero-style policy net? (measured 2026-09-28)

The question was whether our policy net's plateau is a *representation* limit. Four
measurements say it is not capacity — it is generalisation and target quality.
Script: `/workspace/runs/diag/pol_quality.py` (top-1/top-3/CE against the teacher's
own distributions on `data/teacher_out/val_policy`).

**1. Policy quality is invariant to scale.** All four policy nets we trained sit in
a 0.7-percentage-point band, spreading probability over ~7 of ~105 legal moves:

| policy net | val loss | top-1 vs teacher | top-3 | own entropy |
|---|---|---|---|---|
| v1x (promoted) | 1.8760 | 38.9% | 67.2% | 1.97 nats |
| sup2 (old 3252) | 1.8858 | 38.6% | 66.1% | 1.91 |
| full 1.2M steps | 1.8665 | 39.1% | 66.5% | 1.93 |
| l1 2048 | 1.9321 | 38.4% | 65.2% | 1.97 |

3x the budget, half the width and a different bucket scheme all land in the same
place. This is a plateau, not an undertrained net.

**2. There is a large gap to the achievable floor.** The teacher's MultiPV-8
distributions have entropy **1.00 nats** (~2.7 effective moves; ~7.2 moves carry
nonzero probability out of ~105 legal). That entropy is the irreducible
cross-entropy. Our nets score **2.41** on the same holdout — **~1.4 nats above the
floor**.

**3. The architecture can fit far better when it only has to memorise.** The same
l1-4096 net trained on a single shard reached train CE **0.86** in 4k steps (from
2.09), i.e. at or below the floor. So the function class *can* express much sharper
policies. (Caveat: some records may carry one-hot fallback targets, which lowers
that floor a little; the margin is large enough that the conclusion holds.)

**4. Policy quality does convert to strength, at an estimable rate.** The l1-2048
policy (38.4% top-1) lost ~35 Elo to the promoted net (38.9%) *despite being
faster*, so roughly **50-70 Elo per point of top-1 agreement** (one data point,
confounded with speed — treat as an order of magnitude). Consistently, the
full-budget policy's +0.2 pp / -0.01 val predicted ~+5 Elo and measured +5.3.

**Reading.** "NNUE cannot represent a good policy" is the wrong diagnosis;
"this feature set plus these targets generalises poorly for move ranking" fits the
data. Two causes, both actionable:

- **Inductive bias.** An NNUE hidden layer is a *sum* of per-feature vectors with a
  single nonlinearity, so it only models the conjunctions the feature set hands it.
  Our policy features encode the move itself only as a bucket index
  (type, from, to) plus an SEE-good flag — there are **no move-conditioned
  features**: not "is the destination defended", not "what would the moved piece
  then attack", not "distance to the enemy king". A convolutional/residual net gets
  those interactions from spatial structure for free.
- **Target quality.** Suisho11 MultiPV-8 at 20k nodes, softmaxed, is a crude policy
  target: ~7 nonzero moves and 1.0 nat of its own entropy. AlphaZero-style training
  uses deep MCTS visit counts instead.

**Consequence for the paradigm question (§6).** A policy expressive enough to close
the 1.4-nat gap is a deeper net, and on CPU that costs nodes — which are worth +212
Elo per doubling here, against 12.5 µs per expansion at 0.61 expansions/node today.
So the fix belongs on a GPU, i.e. the dlshogi/JHBR3 design, unless the gain can be
had from better *features and targets* at the same cost. That is the cheap
experiment to run first:

1. add move-conditioned policy features (destination defended, capture value,
   proximity to the enemy king) — same cost class, better bias for the task;
2. retrain the policy on **visit distributions from our own promoted engine at high
   node counts** instead of teacher MultiPV-8 softmax (also sidesteps the
   distillation ceiling of §7C);
3. Gumbel-style datagen (§7D) to make those visit targets better calibrated at the
   800-node generation budget.

## 9. Open questions

- Is the full-budget policy net (+5.3 Elo [−3.7, +14.4], 1,920 pairs) actually
  positive? Resolving ±5 Elo needs several thousand more pairs.
- Does the thread gain hold at floodgate's clock, and how much of the self-play
  +322 survives against a mixed field?
- Where does the remaining ~50% of per-node time go (move generation, tree ops,
  threading, stalls)? Our profile is single-threaded and `-pg`-distorted; a
  multi-threaded profile might expose contention we cannot see.
- Would a *better* SEE-free bucket scheme keep the policy quality while dropping
  the 13.3%?
- Is the policy plateau (§8b) broken by move-conditioned features, by better
  targets, or only by a deeper (GPU) net? The 1.4-nat gap to the floor is the
  largest single unexploited quantity we measured.
- Is there a v1 training budget beyond 1.2M steps that still pays? M2 improved
  0.742 (250k) → 0.710 (1.2M); 2M steps was never run.

---

## 10. Assets

- **Nets in play:** `runs/selfplay/nets/best/{value,policy}.nn` (v1x). Previous
  pairs kept as `*.bak_3252`, `*.bak_sup2`, `*.bak_sup1`.
- **Engine:** branch `nnue-v3` — v3 and v4 architectures (header-version
  dispatch, v1 unaffected), the `LeafMateDepth` default, huge pages,
  `ExpandThreshold`, measurement build flags. All 24 ctest tests pass.
- **Checkpoints:** `runs/v1x/{value,policy}/ckpt_best.pt` (the promoted nets),
  `runs/v2x2/` (round 2), `runs/v3/`, `runs/speed*/`.
- **Gate data:** `runs/diag/<gate>/sprt.json` plus per-round `summary.json` and
  `pairs.jsonl` (every game, with per-move node counts).
- **Data:** `data/pack` (55G), `data/psv` (21G), `data/teacher_out/{value,policy}`
  (deep Suisho11 labels), `data/teacher_out/val_value` (the M2 holdout),
  `runs/selfplay/gen_1..87/data` (self-play records).
- **Docs:** this file, `FINAL_REPORT_2026-09.md`, `HANDOFF.md`,
  `NNUE_V{2,3,4}_DESIGN.md`, `NNUE_V2_POSTMORTEM.md`, `CHANGELOG.md`.
