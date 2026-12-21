# JHBR5 Development Plan: Batched Deeper INT8 CPU Architecture (3460 → 3700+ Elo)

Date: 2026-12-21  
Baseline: `fs5_ab_v1` (HalfKA + FS5 ValueNet `L1=1536/L2=64/L3=96` + FS3/MB3 PolicyNet `L1=4096/48,668` buckets), Floodgate ~3466 Elo, ~400k–700k NPS on 16 threads (Snapdragon X2 Elite Extreme, `neon-i8mm` + LTO).

---

## 1. Motivation & Silicon Findings

Comparing Alpha-Beta + NNUE against MCTS + NNUE cleanly in Shogi requires pushing MCTS + NNUE past its current ~3460–3550 Elo ceiling. Diagnostics from real Floodgate games (e.g. vs `GUUKI_DR7`, ~3776 Elo) and `nets/manifest.json` point to two primary neural bottlenecks:

1. **PolicyNet drop/tactical blindness**: Single-layer `L1=4096 → 48,668` flat linear buckets gets ~54% top-1 on board moves but only **~30% top-1 on drops**, missing non-local tactical drops (e.g. `B*9e`) even after millions of visits.
2. **Middlegame ValueNet capacity**: `fs5_ab_v1` middlegame 1-ply MAE (`0.1441`) is nearly 2× worse than opening MAE (`0.0747`); static shallow MLP leaves struggle on unsettled middlegames without AB's quiescence search.

### Hardware-Verified Snapdragon X2 Elite Extreme Profile (18 cores)
Live micro-benchmarks (`scratch/bench_sme.cc`, bit-exact verified) on this machine showed:
- **Non-streaming SVE2**: 128-bit (`svcntb = 16 B`), same width as NEON.
- **Unbatched 1D NNUE (`B = 1`)**: Private per-core NEON `i8mm` (`SMMLA`) and `SADDW` scale cleanly to 12–16 threads and beat 512-bit Streaming SVE by **3.8×–4.4×** (because Streaming SVE/SME shares ~2 matrix engines across clusters).
- **Batched INT8 GEMM (`B = 16 × N = 64 × K = 2048`)**: **512-bit ARMv9 SME `SMOPA` (`smei8i32`, `RDSVL = 64 B`, 1,024 int8 MACs/instr)** hits **4.38 TOPS on 1 thread, 8.79 TOPS on 4 threads, and 9.40 TOPS on 16 threads** — **13.4× faster than NEON `SMMLA` at 1T** and **3.38× faster even against all 16 cores of NEON `SMMLA`**.

### Portability Across Hardware
Batched INT8 GEMM (`B = 16–32`) is *not* Snapdragon-specific. The same `B = 16–32` weight-reusing GEMM accelerates every modern CPU/GPU:
- **Snapdragon X2 Elite Extreme & Apple Silicon M4**: ARMv9 SME `SMOPA` (1,024 int8 MACs/instr).
- **AMD Zen 4/5 (Ryzen 9950X, EPYC)**: AVX-512 VNNI `VPDPBUSD` (64 int8 MACs/instr; 6–8× weight-bandwidth reduction over `B = 1`).
- **Intel Xeon (Sapphire/Granite Rapids)**: Intel AMX `TDPBSSD` (1,024 int8 MACs/instr).
- **AVX2 / NEON `i8mm`**: 2–3× weight-reuse speedup over `B = 1`.

---

## 2. Engineering Strategy: Single Architecture First + Clean Interface

To avoid shipping untested x86 micro-kernels or maintaining 4 hand-tuned GEMM backends while iterating on network design:
- **Keep a clean ISA-agnostic interface** (`simd::PackGemmWeights` + `simd::GemmI8I8` + `simd_scalar.h` reference).
- **Implement ARM64 first** (`simd_sme.h` + `simd_neon.h`), leaving x86 (`avx2`/`avx512`) falling back cleanly to `scalar::GemmI8I8` until we actually need fast equal-time CPU inference on an x86-64 host.
- **Enforce 3 portability invariants from day 1** so adding x86 AVX-512 VNNI / AVX2 later is a single ~80–120 line header file:
  1. **Row-major `.nn` weights**: `.nn` files always store plain row-major `int8_t[N][K]`; ISA-specific packing runs once at `Load()` via `PackGemmWeights()`.
  2. **Non-negative `[0, 127]` dense activations**: Quantize dense CReLU/SCReLU activations to `[0, 127]` with signed `int8_t` weights `[-128, 127]`. Values in `[0, 127]` share the exact same bit pattern in `uint8_t` (x86 `VPDPBUSD`/`VPMADDUBSW`) and `int8_t` (ARM `SMOPA`/`SMMLA`) with zero zero-point offset math.
  3. **ISA-friendly dimensions**: `B` multiple of 16, `N` multiple of 32 (or 64), `K` multiple of 64.

---

## 3. Five-Phase Development Roadmap

### Phase 1: Portable `GemmI8I8` Primitive & ARM64 SME Backend *(Local CPU — No GPU)*
- Add `JHBR5_ISA=neon-sme` (`-march=armv9-a+lse+dotprod+i8mm+crc+rcpc+sve2+sme`, auto-detected on Linux `aarch64` when `smei8i32` is present and compiler supports `+sme`).
- Add `GemmPackedBytes`, `PackGemmWeights`, and `GemmI8I8` to `nnue/simd.h` and `nnue/simd_scalar.h`.
- Implement:
  - `nnue/simd_sme.h`: 512-bit `SMOPA` (`svmopa_za32_s8_m`) 16×64 tiled kernel (`za0..za3`), fast NEON 4×4 `uint32` on-the-fly `A` packing, and optional concurrency throttling for the shared SME units.
  - `nnue/simd_neon.h`: `SMMLA` (`i8mm`) / `SDOT` / base NEON fallback.
  - `nnue/simd_avx2.h` / `nnue/simd_avx512.h`: clean delegation to `scalar::GemmI8I8` (and stub signature) so x86 builds cleanly without untested SIMD code.
- Verify bit-exact parity (`scalar == neon-sme == neon-i8mm == neon == scalar`) in `test/test_nnue_kernels.cc` across `B ∈ {1, 4, 15, 16, 24, 32}`, `N ∈ {16, 32, 64, 96, 256}`, `K ∈ {64, 256, 2048}` and benchmark 1T..16T throughput.

### Phase 2: Per-Worker Leaf-Batched MCTS (`EvalBatchSize`) *(Local CPU — No GPU)*
- Add `EvalBatchSize` USI option (`default 1` for backward-compatible synchronous MCTS; `1..32`, target `16` for batched nets).
- Implement **per-worker mini-batching** inside `UCTSearcher` (`mcts/uct_search.cc`) and `Evaluator::EvaluateBatch()` (`nnue/evaluator.h`, `nnue/value_net.cc`):
  - Each worker descends up to `B` trajectories using virtual loss, resolving terminals and `EvalCache` hits immediately without entering the batch.
  - Evaluates the collected `1..B` uncached leaves in a single `EvaluateBatch()` call (keeping each worker's Finny cache hot with zero cross-thread queue overhead).
  - Stores results in `EvalCache`, backs up all trajectories, and removes virtual losses.
- **Gate**: Full `ctest` pass + paired SPRT (`EvalBatchSize=16` vs `1` on `fs5_ab_v1` at equal nodes and equal time) to measure exact virtual-loss cost before changing any network.

### Phase 3: Deeper INT8 Batched Architecture (`FS6` ValueNet + `MB4` 2-Layer PolicyNet) *(Code local, training on rented 1× RTX 5090)*
- **ValueNet (`FS6`)**:
  - Sparse HalfKA + Group B L1 (`L1 = 1536–2048`, incremental Finny cache).
  - Quantize `PairwiseMul` directly to `[0, 127]` `int8_t`.
  - Deep INT8 residual MLP (`2304 → 256 → 256 → 256 → 256` with residual skips + phase conditioning + WDL + MLH) powered by `GemmI8I8` (~0.2 µs/pos dense cost at 9 TOPS!).
  - Optional experiment: compact 2D spatial / 81-square token-mixer block implemented purely via `GemmI8I8`.
- **PolicyNet (`MB4` — #1 Elo lever)**:
  - 2-layer INT8 trunk (`L1 → 512 → 256`) + factored move-scoring head combining move-bucket embeddings with rich per-move tactical features (drop piece, target square, enemy-king ring/ray, fork/pin/check, SEE) to close the ~30% drop top-1 gap (`B*9e`-class tactics).
  - Smaller weight footprint (~20–40 MB vs 140 MB) fits inside L2/L3 cache.
- **QAT**: Train all dense INT8 layers with straight-through fake-quantization in `train/model.py` / `train/quantized.py` and verify bit-exact quantized export in `test_net_roundtrip.py`.

### Phase 4: Deep Teacher Distillation & External DAgger *(Rented 1× RTX 5090 cloud box)*
- No x86 AVX-512 VNNI required up front: GPU handles training + FukauraOu labeling, CPU handles feature loading, `phase_gate.py`, and fixed-node SPRT. Equal-time CPU SPRT can run locally on Snapdragon X2 (or add an ~80-line AVX-512 VNNI `GemmI8I8` kernel on the cloud box once the net shape is locked).
- **Stage 1**: Pretrain `FS6`/`MB4` on existing 100M+ corpus; verify `phase_gate` beats `fs5_ab_v1` (target middlegame MAE `< 0.11`, Policy drop top-1 `> 45%`).
- **Stage 2**: Relabel 10M–30M positions with **200–400 node FukauraOu MCTS** (soft policy visit distributions + WDL) and **depth-10+ Suisho12** tactical value labels.
- **Stage 3**: External-opponent DAgger (`JHBR5` vs Suisho12 & FukauraOu, avoiding self-play overfit like `week_g3`), relabeled by the strong teacher, SWA fine-tune, SPRT gated.

### Phase 5: Search Tuning & Controlled AB vs. MCTS Experiment *(Local CPU)*
- Tune `EvalBatchSize` (`8/16/32`), virtual loss at 16 threads, PUCT/FPU, `score_utility_weight`, `mlh_weight`, `PvMateNodes`, and optional shallow leaf quiescence via SPRT.
- Run a controlled **Alpha-Beta vs. MCTS** match using the exact same `FS6` ValueNet at equal nodes and equal wall time across net sizes to measure the true search-algorithm crossover curve.
