# JHBR5 Phase 5 Results: Snapdragon X2 Optimization, Equal-Time SPRT & Search Tuning

Date: 2026-12-23  
Parent Plan: [`docs/BATCHED_INT8_SME_PLAN.md`](BATCHED_INT8_SME_PLAN.md)  
Phase 4 Inputs: `/home/ei/Downloads/shogi/phase4/{value_fs6_swa.nn, policy_mb4_w1024.nn, PHASE4_RESULTS.md}`  
Host: Snapdragon X2 Elite Extreme (WSL2 Linux `aarch64`, 18 cores: 12 Prime + 6 Perf, ARMv9 512-bit SME `SMOPA`, 35 GiB RAM)

---

## 1. Executive Verdict

1. **Engine Throughput & Lock-Free MCTS Breakthroughs (Merged to `main`)**:
   - **Lock-free node state machine** (`mcts/uct_node.h`, `mcts/uct_search.cc`): Replaced per-node `PositionMutex` locking with atomic `TryClaimEval()` / `TryClaimExpand()` (`kFresh → kEvaluating → kEvaluated → kExpanding → kExpanded`). Boosts production `fs5_ab_v1` 16T speed by **+10–15%** (`700k → 804k` startpos, `486k → 535–546k` midgame NPS) with zero search-quality regression.
   - **Byte-level K-major NNZ-sparse NEON matvec (`MatVecSparseU8`)** (`nnue/simd_neon.h`, `nnue/simd.h`): Exploits the **87–89% zero-activation sparsity** after PairwiseMul/SCReLU (`MB4 act`: 12.7% non-zero bytes; `FS6 act`: 11.1% non-zero bytes). Because dense activations are guaranteed in `[0, 127]` and weights in `[-128, 127]`, summing two products (`2 × 127 × (-128) = -32,512`) never overflows `int16_t`, preserving **100% bit-exact parity** with `scalar::GemmI8I8` while cutting L2/SLC weight reads by **3–9×**.
     - `MB4 h1` (`2048→1024`, 16T): `34.41 → 11.23 µs/eval` (**3.07× faster**, `1.43M` evals/s).
     - `FS6 l2` (`3072→256`, 16T): `12.26 → 5.46 µs/eval` (**2.25× faster**, `2.93M` evals/s).
     - Full 16T `B=1` MCTS NPS on `FS6-SWA + MB4-W1024`: **`293k → 513k` startpos (+75%), `247k → 367k` midgame (+49%)** — **beating `EvalBatchSize=16` SME (`500k / 339k`) with zero extra virtual loss**.
   - **Batched SME `PolicyScratch::LogitsBatch`** (`nnue/policy_net.{h,cc}`, `nnue/evaluator.h`): Full 512-bit SME `SMOPA` batching for `MB4` (`B=16`: `34.98 → 10.70 µs/exp`, **3.27×** single-thread speedup) and dynamic batch ramp-up in batched MCTS.
2. **Equal-Time Promotion Gate (Honest Result — `fs5_ab_v1` Retained in Production)**:
   - Even after our +49%–75% `B=1` speedups, **none of the Phase 4 net pairings beat the now-faster `fs5_ab_v1` (`804k / 535k` NPS) at equal wall time on Snapdragon X2**:
     - **`V5 + MB4-W1024`** (strongest candidate): **`-14.5 Elo`** (`23W-0D-25L`, 48g @ 150ms, `0.680×` nodes) and **`-29.0 Elo`** with `CInit=1.35` (`42W-4D-50L`, 96g @ 200ms); pooled equal-time vs new `fs5_ab_v1`: `86W-6D-100L` (`-25.3 Elo`).
     - **`FS6-SWA + MB4-W1024`**: improved `+80 Elo` after `MatVecSparseU8` (`-145.5 → -65.9 Elo` @ 150ms, `0.613×` nodes), still net negative at equal time.
     - **`FS6-SWA + P5`**: `-104.4 Elo` (`17W-0D-31L`, 48g @ 150ms, `0.843×` nodes).
   - **Production nets (`nets/{value,policy}.nn`) remain `fs5_ab_v1`**, now running +10–15% faster via the lock-free MCTS rewrite.

---

## 2. Throughput Benchmarks (Snapdragon X2, `neon-sme`, Bit-Exact Verified)

### 2.1 Single-Thread NNUE Microbenchmark (`bench_nnue`, `test/legal100.sfens`)

| Network | Initial `B=1` | `u32` Sparse `B=1` | **`u8` Sparse `B=1` (Final)** | SME `B=8` | SME `B=16` |
|---|---:|---:|---:|---:|---:|
| `value_fs5` (legacy, 549 MB) | `128.6k/s` (`7.78 µs`) | — | `128.6k/s` (`7.78 µs`) | — | — |
| `policy_fs5` (legacy, 140 MB) | `124.6k/s` (`8.03 µs`) | — | `124.6k/s` (`8.03 µs`) | — | — |
| `value_fs6_swa` (771 MB) | `58.9k/s` (`16.98 µs`) | `74.7k/s` (`13.38 µs`) | **`81.1k/s` (`12.33 µs`, +38%)** | `96.1k/s` (`10.41 µs`) | `110.2k/s` (`9.07 µs`) |
| `policy_mb4_w1024` (75 MB) | `28.6k/s` (`34.98 µs`) | `42.9k/s` (`23.32 µs`) | **`52.3k/s` (`19.11 µs`, +83%)** | `82.9k/s` (`12.06 µs`) | `93.4k/s` (`10.70 µs`) |

### 2.2 Full 16-Thread USI MCTS NPS (`EvalBatchSize=1`, `EvalCacheMB=512`, `TreeMemoryMB=4096`)

| Net Pair (`T=16, B=1`) | Initial `B=1` (Start / Mid) | `u32` Sparse `B=1` | **`u8` Sparse `B=1` (Final)** | `B=16` SME (Start / Mid) | Final vs `fs5_ab_v1` |
|---|---:|---:|---:|---:|---:|
| **`fs5_ab_v1` (baseline)** | `700k / 486k` | `806k / 546k` | **`804k / 535k`** (+15% / +10%) | — | `1.00× / 1.00×` |
| **`V5 + MB4-W1024`** | `360k / 307k` | `465k / 379k` | **`509k / 411k`** (+41% / +34%) | `679k / 445k` | `0.63× / 0.77×` |
| **`FS6-SWA + P5`** | `~480k / 345k` | `634k / 382k` | **`662k / 414k`** (+38% / +20%) | `~580k / ~322k` | `0.82× / 0.77×` |
| **`FS6-SWA + MB4-W1024`** | `293k / 247k` | `458k / 322k` | **`513k / 367k`** (+75% / +49%) | `500k / 339k` | `0.64× / 0.69×` |

---

## 3. Key Architectural & Experimental Findings

### 3.1 Why Per-Worker Leaf Batching (`EvalBatchSize=16`) Failed in MCTS
- **Controlled identical-net test (`Test X`)**: `fs5_ab_v1 (B=1)` vs `fs5_ab_v1 (B=16)` at 4,000 fixed nodes (4T, 96 games): **`B=1` beat `B=16` by `+124.5 Elo` (`63W-3D-30L`, 95% CI `[+51.1, +194.3]`, LOS `99.98%`)**, with `+0.71` ply deeper average PV.
- **Root cause**: Per-worker `B=16` multiplies in-flight virtual losses by `Threads × B` (`64` at 4T, `256` at 16T), heavily distorting shallow/medium MCTS trees. Attempting gentle virtual loss (`vl_win = max(0, prev_q - 0.05)`) plus early flush collapsed effective batch size and halved NPS.
- **Cross-thread cooperative SME batching (`B=1`, 0 extra virtual loss)**: Tested both mutex/CV and spinlock 2-shard implementations (`215k / 129k` NPS on `FS6+MB4`); serializing 16 Oryon cores onto 1–2 leader threads left follower cores spinning and lost decisively to 16 independent private-NEON cores running `MatVecSparseU8` (`513k / 367k` NPS).

### 3.2 Fixed-Node vs. Equal-Time Match Summary (`Candidate` vs. `fs5_ab_v1`)

| Match | Setting | Candidate W-D-L | Elo (95% CI) | Nodes Ratio (`B/A`) |
|---|---|---:|---:|---:|
| **Z1 (Fixed Nodes)**: `FS6-SWA + MB4-W1024` (`B=1`) | 4,000 nodes, 4T, 96g | **`55W-3D-38L`** | **`+62.2`** (`[-7.7, +130.5]`, LOS 95.8%) | `1.000×` |
| **Y (Fixed Nodes)**: `FS6-SWA + P5` (`B=1`) | 4,000 nodes, 4T, 96g | `48W-4D-44L` | `+14.5` (`[-51, +80]`) | `1.000×` |
| **Z2 (PolicyTemp)**: `V5 + MB4` `PolicyTemp=false` vs `true` | 4,000 nodes, 4T, 96g | `48W-8D-40L` (`false`) | `+29.0` for `false` (default) | `1.000×` |
| **E1 (Equal Time, pre-`u8`)**: `FS6-SWA + MB4-W1024` | 100ms, 4T×4w, 96g | `28W-2D-66L` | `-145.5` (`[-212, -73]`) | `0.485×` |
| **E2 (Equal Time, pre-`u8`)**: `V5 + MB4-W1024` | 100ms, 4T×4w, 48g | `21W-2D-25L` | `-29.0` (`[-114, +58]`) | `0.590×` |
| **E3 (Equal Time, pre-`u8`)**: `FS6-SWA + P5` | 100ms, 4T×4w, 48g | `22W-3D-23L` | `-7.2` (`[-98, +84]`) | `0.832×` |
| **U1 (Equal Time, `u8` sparse)**: `V5 + MB4-W1024` | 150ms, 8T×2w, 48g | `23W-0D-25L` | `-14.5` (`[-112, +84]`) | `0.680×` |
| **U2 (Equal Time, `u8` sparse)**: `FS6-SWA + MB4-W1024` | 150ms, 8T×2w, 48g | `19W-1D-28L` | `-65.9` (`[-164, +35]`) | `0.613×` |
| **U3 (Equal Time, `u8` sparse)**: `FS6-SWA + P5` | 150ms, 8T×2w, 48g | `17W-0D-31L` | `-104.4` (`[-200, -3]`) | `0.843×` |
| **C2 (Equal Time, `u8` sparse)**: `V5 + MB4-W1024 (CInit=1.35)` | 200ms, 8T×2w, 96g | `42W-4D-50L` | `-29.0` (`[-91, +34]`) | `~0.68×` |

### 3.3 Search Parameter Tuning (Equal Time, `byoyomi-ms 100`, 4T×4w)

| Experiment | Net | Games | Candidate W-D-L | Elo (95% CI) | Decision |
|---|---|---:|---:|---:|---|
| **T1**: `PvMateNodes=1000` (`MinVisits=128`) vs `0` | `fs5_ab_v1` | 64 | `26W-4D-34L` | `-43.7` (`[-118, +33]`) | Keep `0` |
| **T2 + C1**: `MlhWeight=0.04` vs `0.0` | `fs5_ab_v1` | 64 + 128 = 192 | `94W-8D-90L` (`62-3-63` in C1) | `+7.2` (C1: `-2.7`, noise) | Keep `0.0` |
| **T3**: `ScoreUtilityWeight=0.06` vs `0.0` | `fs5_ab_v1` | 64 | `28W-1D-35L` | `-38.2` (`[-126, +50]`) | Keep `0.0` |
| **T4**: `CInit=1.35` vs `1.171` | `V5 + MB4-W1024` | 64 | `31W-7D-26L` | `+27.2` (`[-49, +102]`) | Helpful for sharper `MB4` logits, still `-29` vs `fs5` in C2 |

---

## 4. Path Forward to Break 3600–3700+ Equal-Time Elo on CPU

Phase 5 established the exact speed/strength boundary on 16-core ARM64 CPUs:
1. **`MatVecSparseU8` eliminated the need for SME leaf-batching (`B=16`)** — private per-core sparse `B=1` NEON now beats 16-leaf SME in real MCTS NPS with zero virtual-loss penalty.
2. **`MB4-W1024` is only ~25 Elo short of beating `fs5_ab_v1` at equal time** despite being trained on only 20k MCTS policy positions (capped by panda5's 100W GPU limit). Two clean ways to cross well past `+50..+100 Elo` equal-time:
   - **Architecture**: Test **`MB4-W512-H2=512`** (`H1=512, H2=512` — halves `h1` cost to `~2.6 µs` and pushes `V5 + MB4` to `~0.83×` nodes while avoiding `H2=256`'s rank bottleneck).
   - **Distillation scale (rented RTX 5090)**: Distill `MB4` and a spatial/cross-square `FS7` ValueNet from **10M–30M FukauraOu 200–400n MCTS + Suisho12 depth-12+** labels so equal-node neural gain reaches `+100–200 Elo` instead of `+35–45 Elo`.
3. **Controlled Alpha-Beta vs. MCTS Experiment**: Ready to run using the same `ValueNet` (`fs5` or `fs6_swa`) whenever requested.
