// JHBR5 NNUE — SIMD abstraction.
//
// Every kernel exists in a scalar reference form (simd_scalar.h) and, when the
// build enables it, an ISA-specific form. The dispatch functions below pick the
// ISA form unless `force_scalar` is set (tests use this to compare the two on
// identical inputs).
//
// Conventions: `n` is the vector length in elements and must be a multiple of
// 32 (i16) so that no tail handling is needed; `stride` is the row length of a
// weight matrix in elements. All pointers must be 64-byte aligned.
//
// ISA selection: CMake option JHBR5_ISA=scalar|avx2|avx512|neon defines
// exactly one of JHBR5_SIMD_SCALAR / JHBR5_SIMD_AVX2 / JHBR5_SIMD_AVX512 /
// JHBR5_SIMD_NEON.

#pragma once

#include <cstddef>
#include <cstdint>

#include "nnue/simd_scalar.h"

#if defined(JHBR5_SIMD_AVX2)
#include "nnue/simd_avx2.h"
#define JHBR5_SIMD_NS avx2
#elif defined(JHBR5_SIMD_AVX512)
#include "nnue/simd_avx512.h"
#define JHBR5_SIMD_NS avx512
#elif defined(JHBR5_SIMD_NEON)
#include "nnue/simd_neon.h"
#if defined(JHBR5_SIMD_SME)
#include "nnue/simd_sme.h"
#define JHBR5_GEMM_NS sme
#else
#define JHBR5_GEMM_NS neon
#endif
#define JHBR5_SIMD_NS neon
#else
#define JHBR5_SIMD_NS scalar
#endif

#ifndef JHBR5_GEMM_NS
#define JHBR5_GEMM_NS JHBR5_SIMD_NS
#endif

namespace jhbr5::simd {

// Set by tests to route every call through the scalar reference.
extern bool force_scalar;

inline const char* BackendName() {
#if defined(JHBR5_SIMD_AVX2)
  return "avx2";
#elif defined(JHBR5_SIMD_AVX512)
  return "avx512";
#elif defined(JHBR5_SIMD_NEON)
#if defined(JHBR5_SIMD_SME)
  return "neon-sme";
#elif defined(__ARM_FEATURE_MATMUL_INT8)
  return "neon-i8mm";
#elif defined(__ARM_FEATURE_DOTPROD)
  return "neon-dotprod";
#else
  return "neon";
#endif
#else
  return "scalar";
#endif
}

// acc[0..n) = bias[0..n)
inline void CopyBias(int16_t* acc, const int16_t* bias, int n) {
  if (force_scalar) return scalar::CopyBias(acc, bias, n);
  JHBR5_SIMD_NS::CopyBias(acc, bias, n);
}

// acc += sum of rows base[adds[i]*stride ..] ; acc -= sum of rows base[subs[j]*stride ..]
inline void UpdateRows(int16_t* acc, int n, const int8_t* base, size_t stride,
                       const int* adds, int n_adds, const int* subs,
                       int n_subs) {
  if (force_scalar) {
    return scalar::UpdateRows(acc, n, base, stride, adds, n_adds, subs, n_subs);
  }
  JHBR5_SIMD_NS::UpdateRows(acc, n, base, stride, adds, n_adds, subs, n_subs);
}

// out[i] = (clamp(acc[i],0,qa) * clamp(acc[i+n/2],0,qa)) >> shift, i < n/2
inline void PairwiseMul(const int16_t* acc, int n, int qa, int shift,
                        int16_t* out) {
  if (force_scalar) return scalar::PairwiseMul(acc, n, qa, shift, out);
  JHBR5_SIMD_NS::PairwiseMul(acc, n, qa, shift, out);
}

// Fused CopyBias + UpdateRows (adds only) + PairwiseMul for scratch accumulators.
inline void AccumulatePairwise(const int16_t* bias, int n, const int8_t* base,
                               size_t stride, const int* adds, int n_adds,
                               int qa, int shift, int16_t* out) {
  if (force_scalar) {
    return scalar::AccumulatePairwise(bias, n, base, stride, adds, n_adds, qa,
                                      shift, out);
  }
  JHBR5_SIMD_NS::AccumulatePairwise(bias, n, base, stride, adds, n_adds, qa,
                                    shift, out);
}

// sum_i a[i]*b[i] as int32 (no overflow protection: callers size the scales)
inline int32_t DotI16I16(const int16_t* a, const int16_t* b, int n) {
  if (force_scalar) return scalar::DotI16I16(a, b, n);
  return JHBR5_SIMD_NS::DotI16I16(a, b, n);
}

inline void DotI16I16x4(const int16_t* a, const int16_t* b0, const int16_t* b1,
                        const int16_t* b2, const int16_t* b3, int n,
                        int32_t out[4]) {
  if (force_scalar) {
    return scalar::DotI16I16x4(a, b0, b1, b2, b3, n, out);
  }
  JHBR5_SIMD_NS::DotI16I16x4(a, b0, b1, b2, b3, n, out);
}

inline int32_t DotI16I8(const int16_t* a, const int8_t* b, int n) {
  if (force_scalar) return scalar::DotI16I8(a, b, n);
  return JHBR5_SIMD_NS::DotI16I8(a, b, n);
}

// Bit-exact packing and readout for bounded non-negative int16 activations
// (0 <= a[i] <= 16383, e.g. PolicyNet hidden vector [0..4096]). `packed` must
// have capacity at least 2*n bytes (64-byte aligned).
inline void PackPolicyHidden(const int16_t* a, int n, int8_t* packed) {
  if (force_scalar) return scalar::PackPolicyHidden(a, n, packed);
  JHBR5_SIMD_NS::PackPolicyHidden(a, n, packed);
}

inline int32_t DotPolicyHiddenx1(const int16_t* a, const int8_t* packed,
                                 const int8_t* b, int n) {
  if (force_scalar) return scalar::DotPolicyHiddenx1(a, packed, b, n);
  return JHBR5_SIMD_NS::DotPolicyHiddenx1(a, packed, b, n);
}

inline void DotPolicyHiddenx4(const int16_t* a, const int8_t* packed,
                              const int8_t* b0, const int8_t* b1,
                              const int8_t* b2, const int8_t* b3, int n,
                              int32_t out[4]) {
  if (force_scalar) {
    return scalar::DotPolicyHiddenx4(a, packed, b0, b1, b2, b3, n, out);
  }
  JHBR5_SIMD_NS::DotPolicyHiddenx4(a, packed, b0, b1, b2, b3, n, out);
}

// Exact int8 x int8 dot products (n % 16 == 0).
inline int32_t DotI8I8x1(const int8_t* a, const int8_t* b, int n) {
  if (force_scalar) return scalar::DotI8I8x1(a, b, n);
  return JHBR5_SIMD_NS::DotI8I8x1(a, b, n);
}

inline void DotI8I8x4(const int8_t* a, const int8_t* b0, const int8_t* b1,
                      const int8_t* b2, const int8_t* b3, int n,
                      int32_t out[4]) {
  if (force_scalar) return scalar::DotI8I8x4(a, b0, b1, b2, b3, n, out);
  JHBR5_SIMD_NS::DotI8I8x4(a, b0, b1, b2, b3, n, out);
}

// Portable batched INT8 GEMM: C[B][N] = A[B][K] * W[N][K]^T (int32).
// Constraints: B >= 1, N % 16 == 0, K % 16 == 0.
// Dense activations should be quantized to [0, 127] so ARM int8xint8 and x86
// uint8xint8 produce bit-identical results without zero-point offsets.
inline size_t GemmPackedBytes(int N, int K) {
  return JHBR5_GEMM_NS::GemmPackedBytes(N, K);
}

inline void PackGemmWeights(const int8_t* W, int N, int K, int8_t* packed) {
  JHBR5_GEMM_NS::PackGemmWeights(W, N, K, packed);
}

inline size_t SparseMatVecBytes(int N, int K) {
#if defined(JHBR5_SIMD_NEON)
  return static_cast<size_t>(N) * static_cast<size_t>(K);
#else
  (void)N;
  (void)K;
  return 0;
#endif
}

inline void PackSparseMatVecWeights(const int8_t* W, int N, int K,
                                    int8_t* dst) {
#if defined(JHBR5_SIMD_NEON)
  neon::PackSparseU8Weights(W, N, K, dst);
#else
  (void)W;
  (void)N;
  (void)K;
  (void)dst;
#endif
}

inline void GemmI8I8(const int8_t* A, const int8_t* W_raw,
                     const int8_t* W_packed, int32_t* C, int B, int N, int K,
                     const int8_t* W_sparse = nullptr) {
  if (force_scalar) return scalar::GemmI8I8(A, W_raw, C, B, N, K);
#if defined(JHBR5_SIMD_NEON)
  // Single-vector matvec (B=1): use byte-level NNZ-sparse NEON when packed
  // sparse weights are provided (requires A[k] in [0, 127]), else 8-row dense.
  if (B == 1) {
    if (W_sparse != nullptr) {
      neon::MatVecSparseU8(A, W_sparse, C, N, K);
      return;
    }
    neon::MatVecI8I8(A, W_raw, C, N, K);
    return;
  }
#else
  (void)W_sparse;
#endif
  JHBR5_GEMM_NS::GemmI8I8(A, W_packed, C, B, N, K);
}

inline void Prefetch(const void* p) {
#if defined(__GNUC__)
  __builtin_prefetch(p, 0, 1);
#else
  (void)p;
#endif
}

}  // namespace jhbr5::simd
