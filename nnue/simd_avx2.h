// JHBR5 NNUE — AVX2 kernels. Semantics: see simd_scalar.h.

#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace jhbr5::simd::avx2 {

// A "tile" is 8 ymm registers of 16 int16 = 128 accumulator lanes. Weight rows
// are int8, so one tile consumes 128 bytes of each row per pass.
constexpr int kTileLanes = 128;
constexpr int kTileRegs = 8;

inline void CopyBias(int16_t* acc, const int16_t* bias, int n) {
  for (int i = 0; i < n; i += 16) {
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i),
                       _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i)));
  }
}

inline void UpdateRows(int16_t* acc, int n, const int8_t* base, size_t stride,
                       const int* adds, int n_adds, const int* subs,
                       int n_subs) {
  for (int t = 0; t < n; t += kTileLanes) {
    __m256i regs[kTileRegs];
    for (int k = 0; k < kTileRegs; ++k) {
      regs[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + t + 16 * k));
    }
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row = base + static_cast<size_t>(adds[r]) * stride + t;
      for (int k = 0; k < kTileRegs; ++k) {
        const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16 * k));
        regs[k] = _mm256_add_epi16(regs[k], _mm256_cvtepi8_epi16(w8));
      }
    }
    for (int r = 0; r < n_subs; ++r) {
      const int8_t* row = base + static_cast<size_t>(subs[r]) * stride + t;
      for (int k = 0; k < kTileRegs; ++k) {
        const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16 * k));
        regs[k] = _mm256_sub_epi16(regs[k], _mm256_cvtepi8_epi16(w8));
      }
    }
    for (int k = 0; k < kTileRegs; ++k) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(acc + t + 16 * k), regs[k]);
    }
  }
}

inline void PairwiseMul(const int16_t* acc, int n, int qa, int shift,
                        int16_t* out) {
  const int half = n / 2;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i qav = _mm256_set1_epi16(static_cast<int16_t>(qa));
  for (int i = 0; i < half; i += 16) {
    __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
    __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + half + i));
    a = _mm256_min_epi16(_mm256_max_epi16(a, zero), qav);
    b = _mm256_min_epi16(_mm256_max_epi16(b, zero), qav);
    __m256i p = _mm256_mullo_epi16(a, b);  // <= qa*qa = 16384, fits int16
    if (shift) p = _mm256_srai_epi16(p, shift);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), p);
  }
}

inline void AccumulatePairwise(const int16_t* bias, int n, const int8_t* base,
                               size_t stride, const int* adds, int n_adds,
                               int qa, int shift, int16_t* out) {
  const int half = n / 2;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i qav = _mm256_set1_epi16(static_cast<int16_t>(qa));
  int t = 0;
  for (; t + 64 <= half; t += 64) {
    __m256i lo[4], hi[4];
    for (int k = 0; k < 4; ++k) {
      lo[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + t + 16 * k));
      hi[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + half + t + 16 * k));
    }
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row = base + static_cast<size_t>(adds[r]) * stride + t;
      for (int k = 0; k < 4; ++k) {
        lo[k] = _mm256_add_epi16(lo[k], _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16 * k))));
        hi[k] = _mm256_add_epi16(hi[k], _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + half + 16 * k))));
      }
    }
    for (int k = 0; k < 4; ++k) {
      __m256i a = _mm256_min_epi16(_mm256_max_epi16(lo[k], zero), qav);
      __m256i b = _mm256_min_epi16(_mm256_max_epi16(hi[k], zero), qav);
      __m256i p = _mm256_mullo_epi16(a, b);
      if (shift) p = _mm256_srai_epi16(p, shift);
      _mm256_store_si256(reinterpret_cast<__m256i*>(out + t + 16 * k), p);
    }
  }
  for (; t < half; t += 16) {
    __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + t));
    __m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + half + t));
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row = base + static_cast<size_t>(adds[r]) * stride + t;
      lo = _mm256_add_epi16(lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row))));
      hi = _mm256_add_epi16(hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + half))));
    }
    __m256i a = _mm256_min_epi16(_mm256_max_epi16(lo, zero), qav);
    __m256i b = _mm256_min_epi16(_mm256_max_epi16(hi, zero), qav);
    __m256i p = _mm256_mullo_epi16(a, b);
    if (shift) p = _mm256_srai_epi16(p, shift);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + t), p);
  }
}

inline int32_t HorizontalSum(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  lo = _mm_add_epi32(lo, hi);
  lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
  lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
  return _mm_cvtsi128_si32(lo);
}

inline int32_t DotI16I16(const int16_t* a, const int16_t* b, int n) {
  __m256i s0 = _mm256_setzero_si256();
  __m256i s1 = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 32) {
    const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
    const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b + i));
    const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16));
    const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b + i + 16));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0, b0));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(a1, b1));
  }
  return HorizontalSum(_mm256_add_epi32(s0, s1));
}

inline void DotI16I16x4(const int16_t* a, const int16_t* b0, const int16_t* b1,
                        const int16_t* b2, const int16_t* b3, int n,
                        int32_t out[4]) {
  __m256i s0 = _mm256_setzero_si256();
  __m256i s1 = _mm256_setzero_si256();
  __m256i s2 = _mm256_setzero_si256();
  __m256i s3 = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 16) {
    const __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b0 + i))));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + i))));
    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + i))));
    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b3 + i))));
  }
  out[0] = HorizontalSum(s0);
  out[1] = HorizontalSum(s1);
  out[2] = HorizontalSum(s2);
  out[3] = HorizontalSum(s3);
}

inline int32_t DotI16I8(const int16_t* a, const int8_t* b, int n) {
  __m256i s0 = _mm256_setzero_si256();
  __m256i s1 = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 32) {
    const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
    const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16));
    const __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16)));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0, b0));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(a1, b1));
  }
  return HorizontalSum(_mm256_add_epi32(s0, s1));
}

inline void PackPolicyHidden(const int16_t* /*a*/, int /*n*/,
                             int8_t* /*packed*/) {}

inline int32_t DotPolicyHiddenx1(const int16_t* a, const int8_t* /*packed*/,
                                 const int8_t* b, int n) {
  return DotI16I8(a, b, n);
}

inline void DotPolicyHiddenx4(const int16_t* a, const int8_t* /*packed*/,
                              const int8_t* b0, const int8_t* b1,
                              const int8_t* b2, const int8_t* b3, int n,
                              int32_t out[4]) {
  __m256i s0 = _mm256_setzero_si256();
  __m256i s1 = _mm256_setzero_si256();
  __m256i s2 = _mm256_setzero_si256();
  __m256i s3 = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 16) {
    const __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(av, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + i)))));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(av, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + i)))));
    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(av, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + i)))));
    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(av, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + i)))));
  }
  out[0] = HorizontalSum(s0);
  out[1] = HorizontalSum(s1);
  out[2] = HorizontalSum(s2);
  out[3] = HorizontalSum(s3);
}

// Single-architecture-first fallback: delegate INT8 dot/GEMM to scalar
// reference until an x86-64 AVX2/AVX-512 VNNI micro-kernel is validated on
// x86 hardware.
inline int32_t DotI8I8x1(const int8_t* a, const int8_t* b, int n) {
  return scalar::DotI8I8x1(a, b, n);
}

inline void DotI8I8x4(const int8_t* a, const int8_t* b0, const int8_t* b1,
                      const int8_t* b2, const int8_t* b3, int n,
                      int32_t out[4]) {
  scalar::DotI8I8x4(a, b0, b1, b2, b3, n, out);
}

inline size_t GemmPackedBytes(int N, int K) {
  return scalar::GemmPackedBytes(N, K);
}

inline void PackGemmWeights(const int8_t* W, int N, int K, int8_t* packed) {
  scalar::PackGemmWeights(W, N, K, packed);
}

inline void GemmI8I8(const int8_t* A, const int8_t* W_packed, int32_t* C,
                     int B, int N, int K) {
  scalar::GemmI8I8(A, W_packed, C, B, N, K);
}

}  // namespace jhbr5::simd::avx2
