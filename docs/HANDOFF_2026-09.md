# JHBR5 Status & Development Plan — Handoff Document

Last updated: 2026-09-19 ~00:45 UTC. Written so a fresh coding agent can pick up
without the prior conversation. Read this fully before acting. The previous
version of this file (the pure-v1x plan) is at
`/workspace/runs/HANDOFF_2026-09-18.bak.md`. Deeper per-run history lives in
`/workspace/runs/v1x/STATE.md`.

**The plan changed on 2026-09-19 (agreed with the user).** Short version:
v1x value keeps training, but the main effort for the next ~day is a set of
cheap **diagnostic measurements** (§3) that decide whether to build a new
"v3" architecture (§4) or to put the remaining rental time into search
tuning + deep teacher labels. The selfplay flywheel is **stopped on purpose**.
Rental window ends **~2026-09-25** — about 6 days left; plan for at most ONE
architecture attempt.

**UPDATE 2026-09-19 13:30 UTC — v3 built, trained, gated: PARITY, parked (§4b).
Biggest finding of the day: `LeafMateDepth` 5→3 = +107..+144 Elo timed (awaiting the
user's go-ahead to change floodgate). Speed nets (value l1 512, policy l1 2048) training.**
Earlier note: v3 was built and trained at the user's request.
The v3 NNUE (layer-stack value head, `JHBR5/docs/NNUE_V3_DESIGN.md`, branch
`nnue-v3`, commit `37add7e`) is implemented and tested, and round-1 training is
running on both GPUs. **See §4b for live state and what to do next.** v1x is
paused (not resumed); its resume points in §0a are still valid. The
M3 search-option SPRTs have started on CPU (§4b).

## 0. New session? Start here

### 0a. Everything died at 2026-09-18 23:36:06 UTC — nothing is running
All four detached jobs (value trainer, policy trainer, flywheel, ckpt watchdog)
died at the same second. Host uptime was 60 days (no reboot), so the most likely
cause is that the jobs were killed together with the CLI session that launched
them, even though they were started with `setsid`. **Cause not verified.**
Consequence: **a job launched from an agent's shell may die when that session
ends.** Options, in order of preference:

1. Ask the user to start long jobs from their own persistent shell (e.g. SSH in
   and run inside `tmux new -s train`). The agent is user `ei` and **cannot use
   supervisor** (`supervisorctl` → PermissionError; sudo needs a password).
2. If launching yourself, use `setsid nohup ... > log 2>&1 < /dev/null &` and
   tell the user explicitly that the job may not outlive the session; check
   liveness first thing in every new session (§0b).

State at the crash (verified 2026-09-19 00:30 UTC):

| what | resume point | notes |
|---|---|---|
| v1x value | `/workspace/runs/v1x/value/ckpt_250000.pt` (loads OK, step 250000) | `ckpt_last.pt` is **truncated (778 MB vs 5.7 GB) — delete it before resuming** |
| v1x policy | `/workspace/runs/v1x/policy/ckpt_best.pt` (loads OK, step 140000) | `ckpt_125000.pt` also OK |
| flywheel | gens 1–86 complete; gen 87 chunks 0–6 complete | `gen_87/data/chunk_7.rec` is partial — delete it. **Do NOT restart the flywheel** (§2) |
| watchdog | `/workspace/runs/v1x/ckpt_rotate.sh` | must run whenever a v1x trainer runs |

### 0b. Liveness check (run first in every session)
```bash
ps -eo pid,etime,cmd | grep -E "train.py|gen_autoloop|ckpt_rotate|sprt_match|jhbr5" | grep -v grep
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
tail -n 3 /workspace/runs/v1x/v1x_{value,policy}.log
df -h /workspace                    # must keep >100G free
```
(`pgrep -af` matches your own shell line — use the `ps | grep -v grep` form.)

### 0c. Recovery commands
```bash
# 1. watchdog first (keeps disk from filling — see §7)
setsid nohup bash /workspace/runs/v1x/ckpt_rotate.sh > /workspace/runs/v1x/ckpt_rotate.log 2>&1 < /dev/null &

# 2. v1x value on cuda:0 — resume with IDENTICAL args (the cosine LR schedule is
#    computed from --steps 1200000; do not change it). Append (>>), don't overwrite, the log.
rm -f /workspace/runs/v1x/value/ckpt_last.pt      # only if truncated — check size first
cd /workspace/JHBR5 && PYTHONPATH=build setsid nohup /venv/main/bin/python -u train/train.py --net value \
  --shards /workspace/data/pack/*.rec /workspace/data/psv/*.rec \
           "/workspace/data/teacher_out/value/*.rec" "/workspace/runs/selfplay/gen_*/data/*.rec" \
  --l1 1024 --batch-size 16384 --steps 1200000 --lr 1e-3 \
  --wdl-lambda 0.7 --workers 6 --device cuda:0 \
  --val-shards "/workspace/data/val/*.rec" --val-every 5000 --save-every 25000 \
  --out /workspace/runs/v1x/value \
  --resume /workspace/runs/v1x/value/ckpt_250000.pt >> /workspace/runs/v1x/v1x_value.log 2>&1 < /dev/null &
```
Caveat: the selfplay glob now also matches gens 71–87 (the original launch
matched fewer gens). This shifts the data mix slightly; it's acceptable, but
note it in STATE.md. To reproduce the original mix exactly, list
`gen_{1..70}` explicitly instead of the glob.

v1x **policy** (cuda:1): resume only as preemptible filler (§2), with the policy
args from `/workspace/runs/v1x/v1x_train.sh` plus
`--resume /workspace/runs/v1x/policy/ckpt_best.pt`, log appended to
`v1x_policy.log`.

## 1. Mission

JHBR5 is a shogi engine (repo `/workspace/JHBR5`, YaneuraOu-derived NNUE code)
with a dual-net architecture: `value.nn` + `policy.nn`, searched with PUCT MCTS
(JHBR3 lineage) at ~100k NPS on 4 threads. The current released pair is rated
**3252 Elo on floodgate**. Goal: **make JHBR5 stronger than 3252** (JHBR3 ≈
3700; initial undertrained JHBR5 ≈ 2950).

## 2. Current strategy (revised 2026-09-19) and why

What the project's own evidence says (see `runs/dist1/FINAL_REPORT.md` §2/§4,
`JHBR5/docs/NNUE_V2_POSTMORTEM.md`):

- **v1 is saturated on the current val metric**: value nets from different
  inits / data mixes / widths (1024 vs 2048) all land at val 0.5734–0.5741;
  value extension made it worse. Policy val gains beyond the first extension
  did not transfer (sup5p 0.518, sup6p 0.488 gates).
- **v2 (more expressive features, speed kept the same) failed** — even at 3× budget.
  Stays parked.
- **What worked**: deep teacher value labels (Suisho11 @150k nodes) — the
  current pair's 20k-node strength comes from the value net, not the policy.
  Policy gains are a low-node (5k) phenomenon.
- **Never tried**: search-parameter tuning. PUCT/FPU constants are JHBR3's
  (tuned for a ResNet with T=1 policy); `UsePolicyTemperature` and
  `UseButterfly` are "off until SPRT-tested" and were never tested.
- **Gate regime mismatch**: all gates are fixed-node 5k/20k; floodgate is timed
  play at likely hundreds of k nodes/move. 5k→20k flips happened 3 times.
- **Selfplay data never helped** (sup4/5/6 with more gens: no promotion), and
  v1x's mix raises selfplay from ~3% (sup2) to ~30% of value data while deep
  teacher labels are only ~5% (6.1 GB of ~118 GB).

Therefore:

| resource | assignment |
|---|---|
| GPU0 | v1x value — resume and finish (~18 h). Low-prior bet (~20–30% chance of an accepted gate), but free. Then the v1x protocol (§5). |
| GPU1 | v1x policy as **preemptible filler** only. Kill it (its ckpts stay) as soon as GPU1 is needed for v3 training (§4) or a deep-label value run. Lowest-value GPU job in the plan. |
| CPU (192 threads) | Diagnostics M1–M4 (§3) first; then Suisho11 deep value labelling and/or search SPSA. **Do not launch flywheel gens 88+.** |

## 3. Diagnostics — do these first (~1 day, mostly CPU)

Goal: decide whether the bottleneck is **eval quality** (→ build v3, §4) or
**search / time / labels** (→ tuning + deep labels, no new arch). Record every
result in a new `/workspace/runs/diag/STATE.md` with raw JSON paths.
Leave CPU headroom for the v1x trainer data workers (≥ 12 threads) when
running many games in parallel.

**M1 — Elo per node doubling (the NPS budget for a slower eval).** The 3252 pair
vs itself, B with 2× the nodes of A, at 5k→10k, 20k→40k, 80k→160k. The engine
has a per-engine `MaxNodes` USI option; pass it via `--option-a/--option-b`.
**Verify first** how `tools/sprt_match.py --nodes` (shared by both sides,
passed to `tools/strength_test.py`) interacts with `MaxNodes` — e.g. run with a
large shared `--nodes` or `--byoyomi-ms` and per-side `MaxNodes`, and check the
per-move node counts in the logs. Use a fixed pair count (e.g. `--max-pairs 200`,
wide SPRT bounds) — the goal is an Elo estimate, not accept/reject.
Output: "doubling nodes ≈ +X Elo at N nodes". Then a 2× slower eval must gain >X
Elo at equal nodes to pay off.

**M2 — Value-net error vs deep teacher.** A held-out teacher value set already
exists: `/workspace/data/teacher_out/val_value/*.rec` (~330k positions, Suisho11
100k-node labels, made by `runs/dist1/val_value_label.sh`; not in any training
glob). `runs/dist1/val_value_interim.sh` shows the pattern: train.py
`--val-shards '/workspace/data/teacher_out/val_value/*.rec'`. Measure the
error vs the teacher score for: sup1 value, the 3252 value
(ckpt `runs/sup2/value/ckpt_best.pt`), v2r1 value, sup4/sup4v2048 value, and
v1x value (at 250k now, and when done). Check the record flags to confirm the
score field is the deep label, and prefer a pure score-target metric
(wdl-lambda → score only) so game-outcome noise is excluded.
If nets that differ in gate strength also differ clearly here while the
one-hot val loss does not, the "saturation" was just noise in the val metric,
and this becomes the value metric from now on. If all nets sit close to the
teacher, the eval is not the bottleneck.

**M3 — Search-tuning headroom.** 5k and 20k-node SPRTs, 3252 pair both sides,
B differing only in: (a) `UsePolicyTemperature=true`; (b) `UseButterfly=true`;
(c) a few manual PUCT points (`CInit`/`CInitRoot` 1.0 / 1.6, `FpuReduction`
0.2 / 0.35). If any shows ≥ +15 Elo, run `tools/run_spsa_tuning.py` over
CInit/CBase/FpuReduction(+Root)/Pst* — it's resumable and written for this
engine's USI options. Search tuning gains carry over to any future net.

**M4 — External anchor at equal time.** `tools/match_vs_yaneuraou.sh` with
YaneuraOu + Suisho11 (`/workspace/Suisho11/`, see `engine_options.txt`) at
equal clock and threads, possibly with Suisho at reduced strength so scores
aren't 0%. Gives a floodgate-like anchor independent of our self-gates, and a
time-based (not node-based) regime. (JHBR3 is NOT on this box.)

### Decision rule after M1–M4
- **M2 shows a clear eval-quality gap AND M1 shows modest Elo per doubling** →
  build v3 (§4) on GPU1, and label more Suisho11 deep value data on CPU in
  parallel.
- **M2 shows little gap, or M3 finds large search gains** → no new arch this
  rental: spend CPU on SPSA search tuning and GPU on value runs weighted
  toward deep teacher labels.
- Either way, add a **timed confirmation gate** (`--byoyomi-ms`/`--main-time-ms`,
  floodgate-like threads) before any promotion from now on.
- Summarize the diagnostics to the user and get approval before committing
  GPU1 to a multi-day v3 run.

## 4. v3 architecture direction (only if §3 says eval quality is the bottleneck)

Not designed yet — write `JHBR5/docs/NNUE_V3_DESIGN.md` and get the user's
approval first, as was done for v2. Direction agreed in principle:

- **Rationale**: JHBR5 is MCTS with nets sized like alpha-beta NNUE nets
  (built for millions of evals/s). MCTS at ~100k NPS uses each eval more
  heavily, so it can afford a much more expensive eval. v2's error was
  requiring no speed loss; v3 deliberately **trades NPS for eval quality**,
  with M1 setting the budget.
- **Deeper dense head after the accumulator**: e.g. 3–4 layers of 128–256
  instead of v1's 16/32. Keep v1's group-A/B features (v2 showed features were
  not the bottleneck).
- **Shared value/policy trunk** (a v2 non-goal): one accumulator pass per node
  instead of two, paying back much of the deeper head's cost.
- **Train value on deep Suisho11 scores** (the one label source that has
  worked); keep the val set, but judge with the M2 metric and the gates.
- Gate at 5k, 20k **and** a timed gate; measure NPS in the same run.
- Reuse the v2 infrastructure pattern: header-version dispatch (v3 =
  `version 3`), v1 path bit-identical, quant check via `quant_gap.py`.

### 4b. v3 round 1 — LIVE (started 2026-09-19 ~03:30 UTC)

**What v3 is**: v1 inputs and feature transformer (so v1's feature set id,
Finny tables and speed stay), with the value head L2→L3→L4 replicated into
**9 layer stacks**. The engine picks the stack per position with
`StackBucket(board, stack_fn)`, the "MoE-like" output bucketing that
Suisho11 and Stockfish use. Two selectors are implemented:
- `stack_fn 1` = **k3k3**: both kings' rank bands. Identical to Suisho11 /
  YaneuraOu `king3_by_king3_bucket`.
- `stack_fn 2` = **hand9**: `min(pieces in both hands / 2, 8)`, a game-progress
  signal.
Value-only; the policy stays v1. Header version 3 (`n_stacks`, `stack_fn`);
v1/v2 unchanged, all 24 ctest pass, ids unchanged.

**Measured before training** (details in the design doc / commit):
- k3k3 is very skewed on real data: stack 8 (both kings home) holds 70% of
  val, 83% of pack/teacher and 96% of selfplay positions. It mostly isolates
  entering-king play. hand9 is balanced (4–18% per stack).
- **v2's phase buckets were constant** (bucket 7 for every sampled position;
  material is conserved in shogi). v2's phase head was a no-op. Recorded in the
  v2 postmortem addendum.
- Speed (bench_nnue, l1 1024, 1 thread): v1 8.76 µs/eval; v3 16/32 heads
  9.0 (k3k3) / 9.1 (hand9) µs (+3–4% value eval ≈ 1–2% NPS); v3 with L2 32 is
  11.0 µs (+25%). Keep L2 16 unless a gate says otherwise.
- **M2 baseline** (`/workspace/runs/v3/m2_eval.py`, held-out Suisho11 100k-node
  set `teacher_out/val_value`, 327,680 positions; lower = better):

  | net | ce_score | mse_ev |
  |---|---|---|
  | sup1 value | 0.72241 | 0.01745 |
  | **sup2 value (the 3252 value net)** best / last | 0.71891 / 0.71955 | 0.01681 / 0.01692 |
  | v2r1 value | 0.71622 | 0.01690 |
  | v1x value @250k (still high LR) | 0.74194 | 0.02404 |

  M2 ranks sup2 > sup1, which matches the gates, so it is a usable metric.

**Runs** (`/workspace/runs/v3/v3_train.sh`; logs `/workspace/runs/v3/<name>.log`;
ckpts `/workspace/runs/v3/<name>/`). Exact sup2 recipe and the **same 280 shards
and seed as sup2**, 400k steps, so `runs/sup2/value` IS the v1 control (the
planned v1c control run was stopped as redundant):

| run | GPU | head | ETA (400k steps, ~231k pos/s) |
|---|---|---|---|
| v3h | cuda:0 | 9 × (16, 32), hand9 | ~2026-09-19 11:30 UTC |
| v3k | cuda:1 | 9 × (16, 32), k3k3 | ~2026-09-19 11:45 UTC |

sup2 reference: val_loss 0.5751 final (best 0.5746 @395k), M2 above.

**v3h (hand9) FINISHED 11:26 UTC:** val_loss 0.5756 (≈ sup2 0.5751, as expected — val never
separates nets). **M2 best of any value net so far: ce_score 0.71545** (sup2 0.71891, v2
0.71622, sup1 0.72241), **mse_ev 0.01672** (sup2 0.01681). The sup2-vs-v3h gap is about the
sup1-vs-sup2 gap. Exported `/workspace/runs/v3/nets/v3h_value.nn` (md5 64fb518fbbb542a5312eb46f5c776325,
qb 1024). Gates: see `/workspace/runs/v3/v3h_post.log` and `/workspace/runs/diag/v3h_value_{5k,20k}.log`.

**Automation running (setsid, may die with the session — check §0b):**
- `/workspace/runs/v3/post_all.sh` runs `post_train.sh v3h` then `post_train.sh v3k`: waits for
  `final val_loss`, then M2, export to `/workspace/runs/v3/nets/<run>_value.nn`,
  quant gap, load check, value-only gates at 5k then 20k. Log: `/workspace/runs/v3/<run>_post.log`.
  While its gates run it creates `/workspace/runs/v3/GATING`.
- `/workspace/runs/diag/m3_queue.sh` runs the M3 gates one after another (m3a policy temperature is
  running; then butterfly, CInit 1.0/1.6, FpuReduction 0.20/0.35) and waits while `GATING` exists.
  Results: `/workspace/runs/diag/<name>.log` (last lines = SPRT verdict + `exit=` 0 accept / 1 reject / 2 undecided).
- Training slows 5–17% while a gate runs (measured 218k / 191k pos/s vs 231k alone).

If the automation died, do the same steps by hand:

**When they finish** (per run):
1. M2: `cd /workspace/runs/v3 && PYTHONPATH=/workspace/JHBR5/build /venv/main/bin/python m2_eval.py <ckpt_best.pt> <ckpt_last.pt>`
   and compare with sup2 above.
2. Export: `cd /workspace/JHBR5 && PYTHONPATH=build /venv/main/bin/python train/export.py --checkpoint /workspace/runs/v3/v3h/ckpt_best.pt --out /workspace/runs/v3/nets/v3h_value.nn`
   (arch/l2/l3/stack_fn read from the ckpt), then the quant check (`quant_gap.py` needs a v3 case, or use
   `test_net_roundtrip`-style comparison) and `build/eval_positions` load check.
3. **Value-only gates** vs the 3252 pair with `/workspace/runs/diag/gate.sh`
   (B = v3 value + 3252 policy):
   `./gate.sh v3h_value_5k 5000 --option-b ValueNet=/workspace/runs/v3/nets/v3h_value.nn`,
   then 20k nodes, then a timed gate for anything accepted or near parity.
4. Winner → consider the full-bank / longer run (v1x-style 1.2M steps) for the
   winning selector, and promotion only on SPRT accept.

**Gate parallelism (measured):** past gates ran only 2 parallel pairs (one per
GPU group, even though the engine is CPU-only). `gate.sh` passes
`-- --gpu-devices none --workers ${GATE_WORKERS:-16}`. With 24 workers, 48-pair
rounds took ~1.5 min (≈32 pairs/min vs 6.7 before, **~5×**), so a 400-pair 5k gate
takes ~13 min. Each engine ran at ~170% CPU rather than 400% (memory-bound NNUE
row fetches), so don't expect linear scaling past that. **Never edit gate.sh /
queue scripts while they run**: bash reads scripts incrementally and a running
copy breaks (this happened once; the SPRT result survived in `sprt.json`).

**M3 results so far** (5k nodes, SPRT [0,10], B = 3252 pair + option):
| gate | pairs | B score | LLR | verdict |
|---|---|---|---|---|
| m3a `UsePolicyTemperature=true` | 288 | 43.1% | −3.42 | REJECTED (≈ −48 Elo) — keep off |
| **m3b `UseButterfly=true`** | 336 | **57.0%** | +3.21 | **ACCEPTED @5k (≈ +49 Elo)** |
| m3c `CInit=CInitRoot=1.0` | 240 | 42.0% | −3.16 | REJECTED |
| m3d `CInit=CInitRoot=1.6` | 400 | 51.7% | +0.59 | undecided (≈ +12) |
| m3e `FpuReduction=0.20` | 400 | 48.4% | −1.37 | undecided |
| m3f `FpuReduction=0.35` | 400 | 49.8% | −0.59 | undecided (neutral) |
| **m3g `UseButterfly=true` @20k** | 288 | **57.3%** | +3.49 | **ACCEPTED @20k (≈ +51 Elo)** |
| m3h `UseButterfly=true` @1 s/move byoyomi | 200 | 49.4% | −0.41 | undecided (≈ −4, CI ≈ −34..+25) |
| m3i butterfly + `CInit=CInitRoot=1.6` @5k | 384 | 56.0% | +3.03 | ACCEPTED (≈ +42; no gain over butterfly alone) |
| m3j `UseButterfly=true` @40k | 240 | 54.6% | +1.44 | undecided (≈ +32) |

**Butterfly verdict: a low-node gain, keep it OFF for floodgate.** Its edge shrinks as
nodes grow: +49 (5k) → +51 (20k) → +32 (40k) → ≈ −4 (1 s/move ≈ 42k nodes); pooled
over the two ~40k gates ≈ +15. Floodgate plays hundreds of k nodes/move, so expect
≈ 0 there. Butterfly costs ~5% NPS. If revisited, SPSA ButterflyDivisor/Reduction at
high node counts or long time control, not at 5k.

**M1 result — Elo per node doubling (3252 pair vs itself, 144 pairs each, `/workspace/runs/diag/m1_*`):**

| match | 2×-nodes side scores | Elo per doubling |
|---|---|---|
| 10k vs 5k | 81.4% | ≈ +256 |
| 40k vs 20k | 77.3% | ≈ +212 |

JHBR5 is still **strongly search-limited** at these depths (self-play exaggerates
doubling gains, but the scale is clear). Consequences:
1. **NPS is very valuable**: at 20–40k nodes, 5% NPS ≈ 15 Elo; 2× NPS ≈ +200.
   This is why butterfly (+32 at fixed 40k, −5% NPS) nets ≈ 0 in timed play.
2. **v3's speed budget is tight**: hand9/k3k3 stacks (+3–4% value-eval time, ~1–2%
   NPS) cost ~3–5 Elo, so the value gain must exceed that. The L2-32 head (+25%
   eval time) would cost ~20–30 Elo. "Trade NPS for eval quality" has little room.
3. **Engine speed may be the biggest lever left**: group B threat features (~77 of
   ~94 rows/eval, from scratch every eval), the from-scratch policy L1, and the
   memory-bound multi-engine scaling. Worth a profiling/optimisation pass (userspace
   profilers only; no perf/eBPF in this container) before more net work.

**BIG RESULT — `LeafMateDepth` (the per-leaf mate probe; floodgate config uses 5):**
NPS at 4 threads, one engine: depth 5 ≈ 86–90k, **depth 3 ≈ 275–282k (3.2×)**, depth 1 ≈ 295–345k.
Timed gate m3k (1 s/move, B = `LeafMateDepth=3`): **ACCEPTED, 69.5% @96 pairs, ≈ +144 Elo**,
LLR +3.43; in-game nodes/move 67.8k (B) vs 43.3k (A) under full machine load.
**Confirmed at 3 s/move (m3l): ACCEPTED, 64.8% @96 pairs, ≈ +107 Elo**, LLR +3.02; nodes/move
194k (B) vs 122k (A). The edge shrinks with the clock (+144 @1 s → +107 @3 s) but stays large.
**10 s/move FINAL (m3o 95 + m3q 96 = 191 pairs, default TreeMemoryMB): depth 3 scores
59.3% ≈ +65 Elo [+37, +95]**, LLR 2.944 = the accept boundary. Nodes/move 409k (depth 5)
vs 677k (depth 3). Edge by clock: +144 (1 s) → +107 (3 s) → +65 (10 s) — shrinking but
clearly positive at floodgate-like depths. **Recommend `LeafMateDepth: 3` for floodgate**
(user decision; YaneuraOu/dlshogi use 5 because their per-leaf eval is far more expensive
than JHBR5's ~9 µs CPU NNUE, so a 5-ply probe costs them relatively little).
m3o ABORTED in round 2: one pair failed with `engine exited (code -9)` = OOM
(16 workers × 2 engines × default `TreeMemoryMB=4096` ≈ 150 GB at 10 s/move), and
`sprt_match` aborts a run if any pair in a round fails. **Long-clock gates need
`--option TreeMemoryMB=1536` and ≤12 workers** (measured: 24 engines ≈ 67 GB).
Rerun m3p (12 workers, **TreeMemoryMB 1536**) came back 47.2% @150 pairs (≈ −20) — **INVALID
for this question**: the cap truncates the search, so depth 3's extra speed is thrown away.
Median nodes/move: m3o (default 4096 MB) A 373k / B 622k = 1.67×; m3p (1536 MB) A 300k /
B 369k = 1.23×. Renamed `m3p_leafmate3_t10000b_INVALID_treecap`. **Long-clock gates: keep the
default TreeMemoryMB and cut workers instead** (8 workers = 16 engines ≈ 80 GB, safe).
Rerun m3q (8 workers, default tree, 96 pairs) started 06:10 UTC 2026-09-20 —
`/workspace/runs/diag/m3q_leafmate3_t10000c.log`; pool with m3o's 95 pairs (same conditions)
via `tools/sprt.py --pentanomial <summed A points> --for-b --elo0 0 --elo1 10`.
**GPUs deliberately idle while the timed gate runs** (trainer data loaders steal memory
bandwidth and would cut the gate's nodes/move, i.e. the regime under test).
**p2048 finished 00:05 UTC:** policy l1 2048 val 1.9321 (sup2 policy 1.8858 — worse, as
expected at half width); export + timed gates pending after m3p.
**10 s/move confirmation requested by the user** (YaneuraOu/dlshogi use 5; they call 7 too
expensive): gate m3o `LeafMateDepth=3` vs default 5 @ byoyomi 10 s, 200 pairs max, started
19:45 UTC (`/workspace/runs/diag/m3o_leafmate3_t10000.log`). The v512 3 s gate (s2) was aborted
at 23 pairs to free the CPU for it; rerun s2 and gate p2048 after m3o finishes.
Depth below 3 (1 s/move, A = depth 3): m3m depth 2: 46.3% @200 (≈ −26, undecided);
m3n depth 1: 49.9% @200 (≈ 0, undecided). **Depth 3 is the recommended value.**
Queue `/workspace/runs/diag/m3_queue4.sh`: m3l depth 3 @3 s/move (DONE, accepted) → m3m depth 2 vs 3 @1 s → m3n depth 1 vs 3 @1 s. **If m3l also accepts, recommend
the user sets `LeafMateDepth: 3` (or the best of m3m/m3n) in the floodgate shgterm config
and re-rates** — do not change the user's floodgate setup without asking.

**v3h gates (value-only, B = v3h value + 3252 policy):** 5k: 46.3% @400 (≈ −26, LLR −2.51,
near rejection); 20k: 49.4% @400 (≈ −4, undecided). **Best M2 of any net, but no playing gain**
(the same pattern as v2 value). An M2 gain of ~0.003 is below what gates can detect.
**v3k (k3k3)** finished 12:29: val 0.5749, M2 last ce_score 0.71537 / mse_ev 0.01667 (≈ v3h).
Gates: 5k 51.1% @400 (≈ +8), 20k 49.3% @400 (≈ −5), both undecided.
**v3 VERDICT: parity with v1 — parked, not promoted** (results table in
`JHBR5/docs/NNUE_V3_DESIGN.md` §8, commit on branch `nnue-v3`). Don't spend more GPU on
layer-stack variants this rental.

**Speed nets (started 12:35 UTC, `/workspace/runs/speed/speed_train.sh`):** with
LeafMateDepth=3 the engine does ~280k nps @4 threads ≈ 14 µs/node/thread, of which value
≈ 8.5 µs and policy ≈ 12.5 µs per expansion (bench_nnue), so the **nets are ~85–90% of
per-node cost**. Bench: value l1 512 = 6.2 µs (−27%); policy l1 2048 = 7.7 µs (−38%).
Training on the exact sup2 recipe/shards, 400k steps:
- `v512` value l1 512, cuda:0, ~242k pos/s → ETA ~20:00 UTC
- `p2048` policy l1 2048, cuda:1, ~92k pos/s → ETA ~22:30 UTC
**v512 FINISHED 18:25 UTC:** val 0.5752 (sup2 0.5751); M2 ce_score 0.71663 (sup2 0.71891,
better) / mse_ev 0.01707 (sup2 0.01681, worse); quant mean 0.0102; load OK. Exported
`/workspace/runs/speed/nets/v512_value.nn` (md5 115df2f1387a8c00568d3e60a2421104). Timed gates
queued in `/workspace/runs/diag/speed_queue.sh` (s1 t1000 → s2 t3000, LMD3 both sides;
logs `/workspace/runs/diag/s*_v512_*.log`).
Then gate them **on the clock (t1000, then t3000) with `LeafMateDepth=3` on BOTH sides**
(pass `--option LeafMateDepth=3` to sprt_match / add `--option-a LeafMateDepth=3
--option-b LeafMateDepth=3` to gate.sh). Fixed-node gates are meaningless for a speed trade.
Note: parallel gates are memory-bound, which favours smaller nets more than a lone
floodgate engine would. Confirm the NPS ratio from the game logs.

**Speed-net gates (timed, LMD3 both sides, A = 3252 pair):** value l1 512 @1 s: 51.3% @200
(≈ +9, parity); policy l1 2048 @1 s: 45.0% @200 (≈ −35); @3 s: 47.0% @160 (≈ −21).
**Shrinking nets naively does not pay** — the policy net's 38% faster expansions lose to its
worse predictions. Target the *threat features* instead (77.5 of ~94 rows/eval, from scratch
every node).

**Huge pages (committed `2602abe`):** `AlignedBuffer` now 2 MB-aligns buffers ≥ 2 MB and calls
`madvise(MADV_HUGEPAGE)` (THP mode here is `madvise`, so plain `aligned_alloc` got 4 KB pages
for ~600 MB tables). bench_nnue A/B on one core: **8.49 → 7.71 µs/eval (−9%)**, policy −3%.
Control binary for A/B: `build-nothp` (configured with `-DJHBR5_DISABLE_HUGEPAGE`).
In flight (`/workspace/runs/diag/speed3_queue.sh`, started 19:40 UTC): quiet-machine NPS A/B
(`speed3_nps.log`) → timed SPRT `t1_hugepage_t1000` (A = build-nothp, B = build) → cheap-option
gates `t2_evalcache512_t1000` (`EvalCacheMB=512` vs default 64) and `t3_leafmateoff_t1000`
(`LeafMateMode=off` vs depth 3).

**CORRECTION — measure speed IN THE ENGINE, not with bench_nnue.** bench_nnue walks random
positions, which maximises cache/TLB misses; the real search has strong locality (finny caches,
eval cache, similar consecutive leaves), so bench gains overstate engine gains. Measured with
`/workspace/runs/diag/nps_probe.py` (4 threads, `go nodes 200000`, 12 positions):

| config | NPS | vs baseline | share of per-node time |
|---|---|---|---|
| baseline (LMD3) | 251k | — | — |
| value l1 512 (bench −27% µs/eval) | 252k | **+0.3%** | value eval is a *small* share |
| policy l1 2048 (bench −38% µs/expansion) | 265k | +5.5% | policy ≈ 15% |
| `LeafMateMode=off` | 313k | **+24%** | the depth-3 mate probe ≈ 20% |

So the earlier "nets are 85–90% of per-node cost" (from bench µs) was WRONG. Also: value eval
does ~94 **random row fetches** per eval and is latency-bound in the *number* of features, not
bandwidth-bound in their width — which is why halving l1 gained nothing. Huge pages likewise
gave −9% µs/eval in bench but only ~+1.5% engine NPS and no Elo (gate t1: 48.8% @200 pairs);
THP is genuinely granted (524 MB of 590 MB RSS), it just does not matter in-search. Keep the
change (harmless) but do not count it as a win.

**In-engine cost shares (engine `bench 100000 4` with the 3252 nets — USE THIS, not bench_nnue):**
baseline 126k nps, evals/s 50k, expansions/s 77k, **cache_hits 500k of 1M nodes**. So
**0.40 value evals per node** (the eval cache already serves ~50%) and **0.61 policy expansions
per node**. Skipping group B entirely: 142k nps = **+12.5%**. Cheap-option gates: `EvalCacheMB=512`
47.5% @200 (no gain — 64 MB suffices, consistent with the 50% hit rate); `LeafMateMode=off`
**REJECTED 39.2% @144 (≈ −76 Elo)** even though it is +24% NPS — the shallow probe earns its cost.
Rough per-node budget: policy expansion ~20%, mate probe ~20%, group B ~12%, value group A +
head small, remainder ~50% tree ops/movegen/threading/stalls. `JHBR5_MEASURE_SKIP_GROUPB`
(commit) is the measurement-only build flag; `build-nogroupb` is configured with it.

## *** 2026-09-26: v1x PROMOTED — floodgate ~3350-3400 (was 3252) ***

**The user ran the v1x pair with `LeafMateDepth: 3` on floodgate and rates ~3350-3400**, i.e.
**+100-150 Elo over the 3252 baseline — the project's goal is met.** All three extended gates
accepted: value-only 56.2% @384p (LLR +3.07), pair 55.3% @400p (+2.95), pair @3 s 60.6% @240p
(+4.05). The v1x pair is now `/workspace/runs/selfplay/nets/best/{value,policy}.nn`
(md5 19ab2edc… / f518a837…); the old 3252 pair is kept as `*.bak_3252`.

**Round 2 finished 2026-09-26** (`/workspace/runs/v2x2/`), both on the full bank, 1.2M steps:
- `pfull` policy l1 4096, full 1.2M steps: **val 1.8665** (v1x policy 1.8760, sup2p_ext 1.8746) —
  the best policy val of the project. Net `runs/v2x2/nets/pfull_policy.nn`.
- `v2048` value l1 2048: val 0.5753 (best 0.5743), **M2 0.70971 / 0.01381** vs v1x's
  0.71010 / 0.01402 — a near-wash, and l1 2048 costs ~4% NPS. Net `runs/v2x2/nets/v2048_value.nn`.
**Round-2 gate verdicts (A = promoted v1x pair, LMD3 both sides):**
r1 pfull policy @1 s 51.4% @400p (+10, undecided); r2 **v2048 value 43.5% @288p REJECTED (−45)**;
r3 pfull policy @3 s 51.0% @320p (+7, undecided). Pooled policy (720 pairs): **+8.4 Elo
[−6.8, +23.8]** — real-looking but not promotable, so `runs/diag/r4_pfull_t1000_seed777`
(1200 pairs, **fresh SEED=777** so it is independent and poolable; `gate.sh` now takes SEED)
is settling it. Nothing else from round 2 is promotable: **the wider value net is worse in play**
(no M2 gain + ~4% NPS cost).

**Final report: `/workspace/runs/FINAL_REPORT_2026-09.md`** — every accepted and rejected
result, the cost model, and the method lessons.

## BREAKTHROUGH 2026-09-24: v1x BEATS THE 3252 PAIR (~+38 Elo)

The v1x runs (v1 architecture, 1.2M-step budget, full bank) were resumed on the 23rd at the
user's request and finished. **First net improvement of the project.** Nets:
`/workspace/runs/v1x/nets/{value,policy}.nn` (md5 19ab2edc47219c739ce6c4544edec1d7 /
f518a8375823ab3f8758090e6cd55277). Value ran its full 1.2M schedule; policy was resumed with
`--steps 720000` (not 1.2M) so its cosine tail completed inside the user's one-day window.

| measure | v1x | 3252 pair (sup2 / sup2p_ext) |
|---|---|---|
| value val_loss | 0.5745 (best 0.5737) | 0.5751 (0.5746) |
| **M2 ce_score** | **0.71010** | 0.71891 |
| **M2 mse_ev** | **0.01402** | 0.01681 (−17%) |
| policy val_loss | 1.8760 | 1.8858 (ext 1.8746) |
| value quant gap | 0.00621 | 0.00882 |
| policy quant | KL 0.00059, top1 98.2% | KL 0.00057, 97.5% |

Gates (timed, LMD3 both sides, A = frozen 3252 pair, `runs/v1x/finalize.log`):

| gate | pairs | B score | Elo | LLR |
|---|---|---|---|---|
| g1 value-only @1 s | 200 | 55.6% | ≈ +39 | +1.49 |
| g2 policy-only @1 s | 200 | 49.4% | ≈ −4 | −0.39 |
| g3 pair @1 s | 200 | 54.4% | ≈ +31 | +1.02 |
| g4 pair @3 s | 160 | 56.7% | ≈ +47 | +1.61 |
| **pair pooled (g3+g4)** | **360** | **55.4%** | **+37.8 [+15.5, +60.4]** | **+2.552** |

The **value** net carries the gain (M2 predicted it); the policy is neutral. Pooled LLR is just
short of the 2.944 accept bound, so `runs/diag/extend_queue.sh` is extending g3 → 400 pairs,
g4 → 320, g1 → 400 (started 16:05 UTC 24th). **Promotion rule stands: copy into
`/workspace/runs/selfplay/nets/best/` only on an accept** (keep `.bak_3252` copies).
Note: extending a gate needs every existing round to have the same requested pair count —
the old partial last rounds were moved to `round_*_partial_saved` (8/8/16 pairs of data set aside).

**Round 2 launched 16:10 UTC 24th (5 days of rental left), `/workspace/runs/v2x2/round2_train.sh`:**
- `v2048`: value **l1 2048**, 1.2M steps, full bank — width costs only **~4% NPS** in-engine
  (207→198k, 237→228k with random nets), because cost is row COUNT not width; the old
  l1-2048 probe was judged on val loss at 400k steps, which we now know is insensitive.
  ~125k pos/s → ETA ~11:30 UTC 26th.
- `pfull`: policy l1 4096, the **full 1.2M** steps (v1x's policy stopped at 720k).
  ~71k pos/s → ETA ~06:30 UTC 26th.
Then: M2 → quant → load check → timed gates vs whatever is best at that point.

## RESULTS 2026-09-21..23 — three speed attempts, all measured

**1. Deferred expansion (`ExpandThreshold`, commit `02bdd47`) — NEGATIVE, keep the default 2.**
NPS 236k (2) → 316k (3, +34%) → 366k (4, +55%) → 409k (6, +73%), but timed gates (1 s/move,
A = 3252 pair) get monotonically worse: threshold 3 47.9% @200 (≈ −15), 4 44.0% @200 (≈ −42),
6 38.5% @144 (**REJECTED**, ≈ −81). Policy priors are worth more than the extra nodes. The
option stays in the engine (default 2 = unchanged behaviour) but do not raise it.

**2. Staged policy readout — NEGATIVE, reverted.** Partial-dot ranking + exact recompute of the
top few gained nothing (266k → 265k at 512 dims, 241k at 256). gprof (single thread, `-pg`,
real nets, `build-prof`) says why:

| % time | function | calls |
|---|---|---|
| 33.6 | `simd::UpdateRows` | 1.1M |
| 10.9 | `PolicyScratch::Logit` | 25.2M |
| 9.9 | `SelectPuctChild` | 6.3M |
| 13.3 (sum) | `SeeGe` + `AttackersTo` + `IsSquareAttacked` + `MoveBucket` | ~25M each |

That 13.3% is **one SEE per legal move per expansion**, purely to pick the policy bucket — which
the readout staging does not touch. Bucket semantics must match training, so removing it needs a
net trained with `--no-see` (see 3b).

**3a. v4 = reduced group B (commit `fbf6dd5`, `docs/NNUE_V4_DESIGN.md`).** Threat pairs only for
enemy-occupied targets, 8 classes; active rows/position 85.7 → 50.9 (−41%). Trained on the sup2
recipe/shards, 400k steps (`runs/speed3/v4value`, val 0.5767 vs sup2 0.5751).
M2: ce_score 0.71723 / mse_ev 0.01720 (sup2 0.71891 / 0.01681) — a wash.
Quiet-machine NPS: 245k → 255k (**+4%**). Net: `runs/speed3/nets/v4_value.nn`.

**3b. No-SEE policy net (`runs/speed2/pnosee`)**, `--no-see`, same recipe, 400k steps:
val 1.9147 (sup2 policy 1.8858 — worse fit, as expected with half the buckets).
Quiet-machine NPS: 245k → 257–268k (**+7%**). Net: `runs/speed2/nets/pnosee_policy.nn`.

**Gates in flight** (`runs/diag/final_queue.sh`, started 13:35 UTC 2026-09-23; timed 1 s/move,
LMD3 both sides, A = 3252 pair): `f1_v4value_t1000` (value only) → `f2_pnosee_t1000`
(policy only) → `f3_pair_t1000` (both). ~40 min each. Promote only on an SPRT accept; both
candidates trade a slightly worse fit for single-digit NPS (≈ +11 and +20 Elo by M1), so parity
or better is the realistic hope.

Also: `s5_v512_t3000` (value l1 512 @3 s) finished 50.6% @160 — parity, as at 1 s.

**Speed backlog, revised by the in-engine numbers:**
0. ~~`LeafMateMode=off`~~ REJECTED (−76 Elo): keep the depth-3 probe.
0b. **No retrain needed, untested:** raise the expansion threshold (expand on the 3rd visit
   instead of the 2nd — 0.61 expansions/node at ~20% of node time; needs a small code change
   plus a USI option), and a staged policy readout (partial dot over the first dims for all
   moves, full dot only for the top few).
1. Cut the NUMBER of threat features (77.5 of ~94 rows/eval), not their width: fewer target
   classes (16 → 8), or only attacks on enemy pieces. Needs a retrain (~8 h).
2. Lazy policy expansion (logits for the top few moves only) — policy is ~15% of node time.
3. Where does the rest go? ~60% is tree ops, movegen, threading and memory stalls; profile that
   before more net work (userspace profilers only in this container).

**Superseded backlog (bench-based, kept for history):**
1. group B threat features: narrower rows for group B only (e.g. 512 while group A stays 1024),
   or fewer threat features/classes — both need a retrain (~8 h) but attack the dominant cost;
2. incremental threat updates along the descent path (hardest; the finny-vs-fresh tests catch bugs);
3. lazy policy expansion: logits for the top few moves only (43 dots → 8–12);
4. re-examine DESIGN §5.2 (incremental accumulators) for group B specifically — the estimates
   there predate the finny tables and the measured 77-row threat cost;
5. batched leaf evaluation (dlshogi-style) — large change to the search loop.

**Gotchas from M1:** `sprt_match --nodes` sends `go nodes N`, which OVERRIDES a per-side
`MaxNodes` option; unequal fixed-node matches need a generous clock
(`--byoyomi-ms 10000`) plus per-side `MaxNodes` (checked in the game logs: A median
5,003 vs B 10,003 nodes/move). For a fixed-length Elo estimate use `--elo0 0
--elo1 0.0001` (±500 bounds DID terminate early on a lopsided match).

**Butterfly is the first accepted gain over the 3252 pair since promotion — but 5k-only
results have faded at 20k before (sup2p_ext policy).** Confirmation queue
`/workspace/runs/diag/m3_queue2.sh` (started ~04:45 UTC): m3g butterfly @20k →
m3h butterfly @1 s/move byoyomi (200 pairs max) → m3i butterfly + CInit 1.6 @5k.
If 20k AND timed both hold (accept, or clearly positive), switch `UseButterfly`
on for floodgate (engine option or the shgterm config
`JHBR5/tools/shgterm-config.example.yaml`), tell the user, and re-rate. Consider SPSA
(`tools/run_spsa_tuning.py`) over ButterflyDivisor/ButterflyReduction/CInit afterwards.
`gate.sh` now also takes `t<ms>` (byoyomi) instead of nodes, and `MAX_PAIRS`.

v3 val at 50k steps (sup2 same step 0.6079): v3h 0.6068, v3k 0.6039 — early, noisy.

### 4a. Finny tables are ALREADY implemented — where the eval cost really is

Checked 2026-09-19. JHBR5 already uses Finny tables (accumulator caches,
the Stockfish bitboard-snapshot form) — do not propose them as a new speedup.

- **Where**: `ValueScratch` (`nnue/value_net.h:66-72`) holds, per search
  thread, `cache_acc_[2 perspectives][81 king squares][l1]` + snapshot
  `FrameState state_[2][81]` (bitboards per owner × type + hand counts).
  `ValueScratch::RefreshFrame` (`nnue/value_net.cc:103`) picks the entry for
  the current king square (bias + empty snapshot on first use), diffs it via
  `GroupADiff` (`nnue/features.cc:185`: bitboard XOR per type, thermometer
  hand slots), applies only the changed rows and updates the snapshot — lookup
  and store are the same routine. Caches are lock-free, kept across
  searches/games, reset only on net load. Rationale in `docs/DESIGN.md` §5
  (option (c), chosen over YaneuraOu's `USE_FINNY_TABLES` index-list variant).
  v2 uses the same mechanism with 9 king buckets (`RefreshFrameV2`).
- **Difference from alpha-beta engines**: there is no incremental update
  along make/unmake at all — *every* value eval goes through the Finny table
  (right for MCTS: leaves arrive in no fixed make/unmake order, and consecutive
  leaves in one thread are usually a few pieces apart).
- **What is NOT cached**:

  | part of the eval | how computed | measured cost |
  |---|---|---|
  | value group A (king × piece, both perspectives) | Finny table | ~14.5 rows/eval |
  | value group B (absolute slots + threat pairs) | from scratch every eval | ~66 rows/eval |
  | policy L1 (piece-square + attacked/defended flags) | from scratch every expansion | full feature list |

  Source: `docs/DESIGN.md:30` — dev machine, 1 thread, AVX2, **random nets**:
  172k value evals/s (5.8 µs), 106k policy expansions/s (9.5 µs). Not yet
  measured on this box with the real 3252 nets.

**Implications for v3:**
1. The Finny speedup is already banked, so it opens no new headroom here. It
   also explains why v2's "9× better cache hit rate" gained little: group A
   was already cheap.
2. Eval cost is dominated by **group B threat features (~4.5× group A's rows)
   and the from-scratch policy L1**. To fund a deeper head, look for savings
   there: an incremental/partly-cached threat accumulator; a Finny cache for
   the policy's piece-square part (DESIGN.md §5.3 rejected it because
   attack flags change almost every move, but measure it); a shared
   value/policy trunk so one accumulator serves both.
3. **Before writing the v3 design**, run `build/jhbr5`'s `bench` (see
   `tools/benchmark.py`) on this box with the real 3252 nets
   (`/workspace/runs/selfplay/nets/best/`) and record the value/policy/search
   time split and the `rows_a/rows_b` counters (`ValueScratch::rows_a()/rows_b()/evals()`)
   in `/workspace/runs/diag/STATE.md`. Together with M1 this sets v3's
   speed budget.

## 5. v1x protocol — when a v1x trainer finishes (still valid)

All commands run from `/workspace/JHBR5` with `PYTHONPATH=build` and
`/venv/main/bin/python`.

**Value finishes first (~18 h after resume). Run its gate while other work continues.**
**From now on, also add a timed confirmation gate (`--byoyomi-ms`/`--main-time-ms`)
before any promotion (§3 decision rule).** Also report its M2 metric (§3).

1. **Export** (arch is auto-read from the ckpt; value qb auto-calibrates):
   ```bash
   mkdir -p /workspace/runs/v1x/nets
   cd /workspace/JHBR5 && PYTHONPATH=build /venv/main/bin/python train/export.py \
     --checkpoint /workspace/runs/v1x/value/ckpt_best.pt \
     --out /workspace/runs/v1x/nets/value.nn
   ```
2. **Quantization recheck** (float-vs-engine gap). NOTE: `quant_gap.py`'s
   one-off CLI mode always runs the *policy* check. For value nets use
   `/workspace/runs/v3/value_quant_gap.py` (v1 and v3):
   ```bash
   PYTHONPATH=build /venv/main/bin/python /workspace/runs/v3/value_quant_gap.py \
     /workspace/runs/v1x/value/ckpt_best.pt 512      # sup2 reference: mean 0.00882
   PYTHONPATH=build /venv/main/bin/python /workspace/runs/v2x/quant_gap.py \
     512 "v1x policy" /workspace/runs/v1x/policy/ckpt_best.pt v1   # policy only
   ```
   Expect KL ≲ 0.001 / top1 ≳ 97% for policy; small WDL diffs for value.
   Quantization has been measured a non-issue (§6) — this is a sanity check.
3. **Engine load check** (plain sfen file only, NOT "startpos moves" lines):
   ```bash
   build/eval_positions /workspace/runs/v1x/nets/value.nn \
     /workspace/runs/selfplay/nets/best/policy.nn <sfenfile>
   ```
4. **SPRT gates vs the 3252 pair** with `tools/sprt_match.py`. **A is always the
   frozen 3252 baseline; B is the candidate. The gate JSON `score` field is the
   B side** (this was misread once — be careful).
   ```bash
   /venv/main/bin/python tools/sprt_match.py \
     --engine-a build/jhbr5 --engine-b build/jhbr5 \
     --option-a ValueNet=/workspace/runs/selfplay/nets/best/value.nn \
     --option-a PolicyNet=/workspace/runs/selfplay/nets/best/policy.nn \
     --option-b ValueNet=/workspace/runs/v1x/nets/value.nn \
     --option-b PolicyNet=/workspace/runs/selfplay/nets/best/policy.nn \
     --option Threads=4 \
     --openings /workspace/JHBR5/build-strength/openings-512.txt \
     --nodes 5000 --elo0 0 --elo1 10 \
     --round-pairs 25 --max-pairs 400 \
     --output /workspace/runs/v1x/gate_value_only
   ```
   Gate order:
   - **value-only** (B = v1x value + 3252 policy) as soon as value is exported.
   - **policy-only** (B = 3252 value + v1x policy) when policy is done.
   - **pair** (B = both v1x nets) @5k nodes.
   - **20k-node confirmatory** for anything that accepts or lands near parity
     (deeper search amplifies value fidelity; v2 passed 5k and failed 20k).
5. **Promotion**: any SPRT-accepted net → copy into
   `/workspace/runs/selfplay/nets/best/` (value.nn and/or policy.nn), keeping
   a `.bak_3252` copy of the replaced file first. (The flywheel is stopped; if it
   is ever restarted it reads `nets/best/` at each chunk start.)
6. **Report** everything (val curve, quant gap, gate JSONs, decision) in
   `/workspace/runs/v1x/STATE.md` and summarize to the user.

Baseline md5s (the 3252 pair — verify before gating):
`a82d36672e1c1006b1feae8a87ed420d` value.nn,
`a33fe929ab5fdc45235b180bcb6c7107` policy.nn.

## 6. Settled results — do NOT re-litigate

- **v2 architecture is parked.** v2r1 (400k steps, sup2 mix): value val
  0.5764 ≈ v1's 0.5751; policy val 1.9408 vs v1's 1.8858; gates: value-only
  +8 tie, policy-only −75 REJECTED, pair −70 @5k / −80 @20k REJECTED.
  v2x (v2 policy, full 1.2M-step budget, full bank): val 1.9012; policy-only
  −26 undecided @400 pairs; pair +1 parity @5k, **−45 REJECTED @20k**.
  Conclusion: v2 was undertrained at 400k, but even at 3× budget it only
  reaches 5k parity and loses at 20k — deeper search amplifies value fidelity,
  where v2 has no edge. v2 code remains committed in the repo (docs in
  `JHBR5/docs/`, commits up to `738c00b`).
- **Quantization is a non-issue.** Measured float-vs-engine gap on 512 val
  records (`/workspace/runs/v2x/quant_gap.py`): policy v1 KL 0.00057 /
  top1 97.5%, v2 0.00064 / 98.0%, v2x 0.00079 / 97.9%; value v2 quantizes
  *better* than v1 (0.0043 vs 0.0088 WDL diff). No QAT needed.
- **Data**: v1x trains on everything processed: pack (55G) + psv (21G) +
  teacher_out (148M positions, MultiPV-8 distributions from Suisho11) +
  selfplay gens 1–70 ≈ 920 shards, ≈ 800M+ positions (≈ 12 epochs over 1.2M
  steps). `/workspace/training_data` (61G raw) is fully converted into pack.
  Policy targets: selfplay records carry real visit counts; teacher has
  MultiPV-8 distributions; pack/psv fall back to one-hot on the played move
  (`--policy-target auto`). The val set (`/workspace/data/val/*.rec`) is
  one-hot-only — consistent across all runs, so val losses are comparable
  across runs but NOT across architectures with different val mixes (they are
  consistent here).
- **Frozen baseline**: the 3252 pair is `/workspace/runs/selfplay/nets/best/` —
  gate against it, never overwrite except on SPRT-accepted promotion.

## 7. The disk-full incident (2026-09-18 ~19:00 UTC) — rules

Disk hit 100% from concluded runs' periodic checkpoints (~340G). Cleaned by
deleting `ckpt_[0-9]*.pt` (numbered only) in
`/workspace/runs/{v2/value,v2/policy,v2x/policy,sup1,sup2,sup3,sup4,sup4v2048,sup2p_ext,sup2v_ext,sup5p_ext}`,
keeping ckpt_best/ckpt_last per run → 265G freed. The value trainer's in-flight
save was corrupted; `ckpt_25000.pt` was verified intact and the run was resumed
with identical args (`--resume` restores weights+optimizer+step; the same
`--steps 1200000` keeps the cosine LR schedule correct).

**Never delete:** `/workspace/runs/selfplay/gen_*/data/`, `/workspace/data/`,
any `nets/` dir, `ckpt_best.pt` / `ckpt_last.pt` anywhere,
`/workspace/training_data` (user's raw data).
**Safe to delete when disk pressure returns:** numbered `ckpt_[0-9]*.pt` from
any concluded run (keep them in the two *live* v1x dirs — the watchdog handles
those).

## 8. Gotchas learned the hard way

- **Early v1x val losses read higher than sup2's finals.** The 1.2M-step cosine
  holds LR at 1e-3 for a long time; vals only become comparable near
  convergence. Do not panic at step ~250k, do not declare victory either.
- **Gate JSON `score` is the B (candidate) side.** A is always the 3252 pair.
- `eval_positions` chokes on `startpos moves ...` lines — feed plain sfens.
- Value trainer was killed once by a full disk mid-save; on resume, delete a
  corrupt `ckpt_last.pt` and resume from the newest verified numbered ckpt.
- The policy net trains ~3.6× slower than value (64k vs 232k pos/s): ~28k
  steps/h policy vs ~52k steps/h value. (The old handoff's 76 h policy ETA was
  wrong; a full 1.2M-step policy run is ~43 h.)
- Detached jobs launched from an agent session died with it once (§0a) —
  always run the §0b liveness check at session start.
- `pgrep -af <pattern>` matches the calling shell itself; use `ps | grep -v grep`.

## 9. Key paths & commands

| What | Path |
|---|---|
| Engine repo | `/workspace/JHBR5` (build dir `build/`, binary `build/jhbr5`) |
| Training code | `JHBR5/train/{train.py,model.py,data.py,export.py,quantized.py}` |
| Gate tool | `JHBR5/tools/sprt_match.py` (+ `sprt.py`) |
| Openings | `JHBR5/build-strength/openings-512.txt` |
| Val shards | `/workspace/data/val/*.rec` |
| Live runs | `/workspace/runs/v1x/{value,policy}/`, logs `v1x_{value,policy}.log` |
| Flywheel | `/workspace/runs/selfplay/gen_*/data/`, `nets/best/` |
| Run history | `/workspace/runs/v1x/STATE.md` |
| Quant checker | `/workspace/runs/v2x/quant_gap.py` |
| Held-out deep-teacher value set (M2) | `/workspace/data/teacher_out/val_value/*.rec` |
| SPSA search tuner | `JHBR5/tools/run_spsa_tuning.py` |
| Equal-time vs YaneuraOu | `JHBR5/tools/match_vs_yaneuraou.sh`, Suisho11 in `/workspace/Suisho11/` |
| Diagnostics results | `/workspace/runs/diag/STATE.md` (create) |
| Old handoff (pure v1x plan) | `/workspace/runs/HANDOFF_2026-09-18.bak.md` |

Python: always `/venv/main/bin/python` with `PYTHONPATH=/workspace/JHBR5/build`
(pyext module `jhbr5` is built there; BatchReader arch=0 v1 / arch=2 v2).

Rebuild engine after C++ changes: `cd /workspace/JHBR5/build && make -j` (the
Makefile in YaneuraOu was already fixed for the Suisho11-derived build earlier
in this project).

## 10. Next steps in order

1. **Now**: §0c recovery — watchdog, then v1x value on GPU0. Delete
   `gen_87/data/chunk_7.rec`. Do **not** relaunch the flywheel.
2. GPU1: resume v1x policy as preemptible filler (or leave idle if v3/deep-label
   work is about to start).
3. **Day 1 (CPU)**: diagnostics M1–M4 (§3); M3 (search options) and M2 (held-out
   teacher value metric) first — they are the cheapest and most informative.
   Write results to `/workspace/runs/diag/STATE.md`.
   Also run the eval-cost `bench` with the real nets (§4a item 3).
4. Report M1–M4 to the user with numbers and a recommendation per the §3 decision
   rule; get approval for v3 (design doc first, §4) or for the
   tuning + deep-label path.
5. When v1x value finishes: §5 protocol (export → quant → load → gates incl.
   20k and timed confirm → promote only on SPRT accept).
6. If search tuning finds gains: SPSA → SPRT-confirm (5k, 20k, timed) → put the
   new defaults into the engine / floodgate config, and tell the user to
   re-rate on floodgate.
7. Before the rental ends (~Sep 25): make sure the best nets + any tuned
   options are packaged (as `/workspace/JHBR5_final_nets_20260912.tar.gz` was)
   and everything is documented in STATE.md files and this handoff.

## 11. What the user cares about

- Don't stop unless input is genuinely needed; the user explicitly trusts the
  agent to run the pipeline end-to-end ("please don't stop unless you need my
  input").
- The user values honest measurement over optimism: rejected candidates were
  reported as rejected. Keep it that way.
- Communication: concise status with real numbers (step/val/eta, gate scores).
- Architecture changes need a written design doc approved by the user before
  implementation (v2 precedent) — and before committing a GPU for days.
