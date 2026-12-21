// JHBR5 NNUE — ARMv9 512-bit SME (SMOPA) batched INT8 GEMM kernel.
//
// Accelerates GemmI8I8(A[B][K], W_packed[N][K], C[B][N]) using 512-bit SME
// outer products (`svmopa_za32_s8_m`, 16x16x4 = 1,024 int8 MACs/instruction).
// Unbatched 1D NNUE kernels remain in simd_neon.h where private per-core NEON
// pipelines beat cluster-shared Streaming SVE by ~4x on Snapdragon X2.
//
// Constraints: B >= 1, N % 16 == 0, K % 16 == 0.
// Semantics: bit-identical to simd_scalar.h::GemmI8I8.

#pragma once

#include <arm_neon.h>
#include <arm_sme.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <semaphore>
#include <vector>

#include "nnue/simd_neon.h"

namespace jhbr5::simd::sme {

namespace detail {

// Runtime check that hardware SME streaming vector length is 64 bytes (512 bits).
inline bool IsSme512() {
  static const bool ok = []() {
    uint64_t svl = 0;
    asm volatile("rdsvl %0, #1" : "=r"(svl));
    return svl == 64;
  }();
  return ok;
}

// Cap concurrent threads entering the shared SME matrix engines on multi-core
// ARMv9 SoCs (e.g. Snapdragon X2 Elite Extreme saturates ~9 TOPS at 4 threads).
inline std::counting_semaphore<4>& SmeConcurrencyGate() {
  static std::counting_semaphore<4> sem(4);
  return sem;
}

// Pack `rows` (1..16) of row-major A[rows][K] into SME layout [K/4][16][4].
// Rows >= `rows` are zero-padded. Uses NEON 4x4 uint32 transpose when full.
inline void PackA16(const int8_t* A, int rows, int K, int8_t* A_sme) {
  const int k_blocks = K / 4;
  if (rows == 16) {
    for (int r = 0; r < 16; r += 4) {
      const auto* p0 = reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r + 0) * K);
      const auto* p1 = reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r + 1) * K);
      const auto* p2 = reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r + 2) * K);
      const auto* p3 = reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r + 3) * K);
      for (int kb = 0; kb < k_blocks; kb += 4) {
        const uint32x4_t v0 = vld1q_u32(p0 + kb);
        const uint32x4_t v1 = vld1q_u32(p1 + kb);
        const uint32x4_t v2 = vld1q_u32(p2 + kb);
        const uint32x4_t v3 = vld1q_u32(p3 + kb);
        const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
        const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
        const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
        const uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));
        vst1q_u32(reinterpret_cast<uint32_t*>(A_sme + static_cast<size_t>(kb + 0) * 64 + r * 4),
                  vreinterpretq_u32_u64(vzip1q_u64(t0, t2)));
        vst1q_u32(reinterpret_cast<uint32_t*>(A_sme + static_cast<size_t>(kb + 1) * 64 + r * 4),
                  vreinterpretq_u32_u64(vzip1q_u64(t1, t3)));
        vst1q_u32(reinterpret_cast<uint32_t*>(A_sme + static_cast<size_t>(kb + 2) * 64 + r * 4),
                  vreinterpretq_u32_u64(vzip2q_u64(t0, t2)));
        vst1q_u32(reinterpret_cast<uint32_t*>(A_sme + static_cast<size_t>(kb + 3) * 64 + r * 4),
                  vreinterpretq_u32_u64(vzip2q_u64(t1, t3)));
      }
    }
    return;
  }

  std::memset(A_sme, 0, static_cast<size_t>(k_blocks) * 64);
  for (int r = 0; r < rows; ++r) {
    const auto* src = reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r) * K);
    for (int kb = 0; kb < k_blocks; ++kb) {
      std::memcpy(A_sme + static_cast<size_t>(kb) * 64 + r * 4, src + kb, 4);
    }
  }
}

// Compute C[rows][N] for one 16-row A_sme panel against packed W[N/16][K/4][16][4].
// Processes 64 output columns per K pass using all 4 ZA tiles (za0..za3), then
// 16-column tail tiles using za0.
__arm_locally_streaming __arm_new("za") inline void SmopaPanel16(
    const int8_t* A_sme, const int8_t* W_sme, int32_t* C, int rows, int N,
    int K) {
  const svbool_t pg = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const int k_blocks = K / 4;
  const size_t panel_bytes = static_cast<size_t>(k_blocks) * 64;

  int n = 0;
  for (; n + 64 <= N; n += 64) {
    const int nb = n / 16;
    const int8_t* w0 = W_sme + static_cast<size_t>(nb + 0) * panel_bytes;
    const int8_t* w1 = W_sme + static_cast<size_t>(nb + 1) * panel_bytes;
    const int8_t* w2 = W_sme + static_cast<size_t>(nb + 2) * panel_bytes;
    const int8_t* w3 = W_sme + static_cast<size_t>(nb + 3) * panel_bytes;
    svzero_za();
    for (int kb = 0; kb < k_blocks; ++kb) {
      const size_t off = static_cast<size_t>(kb) * 64;
      const svint8_t av = svld1_s8(pg, A_sme + off);
      svmopa_za32_s8_m(0, pg, pg, av, svld1_s8(pg, w0 + off));
      svmopa_za32_s8_m(1, pg, pg, av, svld1_s8(pg, w1 + off));
      svmopa_za32_s8_m(2, pg, pg, av, svld1_s8(pg, w2 + off));
      svmopa_za32_s8_m(3, pg, pg, av, svld1_s8(pg, w3 + off));
    }
    for (uint32_t r = 0; r < static_cast<uint32_t>(rows); ++r) {
      int32_t* dst = C + static_cast<size_t>(r) * N + n;
      svst1_hor_za32(0, r, pg32, dst + 0);
      svst1_hor_za32(1, r, pg32, dst + 16);
      svst1_hor_za32(2, r, pg32, dst + 32);
      svst1_hor_za32(3, r, pg32, dst + 48);
    }
  }
  for (; n < N; n += 16) {
    const int nb = n / 16;
    const int8_t* w0 = W_sme + static_cast<size_t>(nb) * panel_bytes;
    svzero_za();
    for (int kb = 0; kb < k_blocks; ++kb) {
      const size_t off = static_cast<size_t>(kb) * 64;
      const svint8_t av = svld1_s8(pg, A_sme + off);
      svmopa_za32_s8_m(0, pg, pg, av, svld1_s8(pg, w0 + off));
    }
    for (uint32_t r = 0; r < static_cast<uint32_t>(rows); ++r) {
      svst1_hor_za32(0, r, pg32, C + static_cast<size_t>(r) * N + n);
    }
  }
}

}  // namespace detail

inline size_t GemmPackedBytes(int N, int K) {
  return static_cast<size_t>(N) * static_cast<size_t>(K);
}

inline void PackGemmWeights(const int8_t* W, int N, int K, int8_t* packed) {
  if (!detail::IsSme512()) {
    neon::PackGemmWeights(W, N, K, packed);
    return;
  }
  const int k_blocks = K / 4;
  const size_t panel_bytes = static_cast<size_t>(k_blocks) * 64;
  for (int nb = 0; nb < N / 16; ++nb) {
    detail::PackA16(W + static_cast<size_t>(nb * 16) * K, 16, K,
                    packed + static_cast<size_t>(nb) * panel_bytes);
  }
}

inline void GemmI8I8(const int8_t* A, const int8_t* W_packed, int32_t* C,
                     int B, int N, int K) {
  if (!detail::IsSme512()) {
    neon::GemmI8I8(A, W_packed, C, B, N, K);
    return;
  }
  constexpr int kStackMaxK = 4096;
  alignas(64) int8_t stack_buf[16 * kStackMaxK];
  int8_t* a_sme = stack_buf;
  if (K > kStackMaxK) {
    thread_local std::vector<int8_t> heap_buf;
    heap_buf.resize(static_cast<size_t>(16) * K);
    a_sme = heap_buf.data();
  }

  for (int b0 = 0; b0 < B; b0 += 16) {
    const int rows = std::min(16, B - b0);
    detail::PackA16(A + static_cast<size_t>(b0) * K, rows, K, a_sme);
    auto& gate = detail::SmeConcurrencyGate();
    gate.acquire();
    detail::SmopaPanel16(a_sme, W_packed, C + static_cast<size_t>(b0) * N,
                         rows, N, K);
    gate.release();
  }
}

}  // namespace jhbr5::simd::sme
