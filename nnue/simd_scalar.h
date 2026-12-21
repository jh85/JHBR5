// JHBR5 NNUE — scalar reference kernels. These define the semantics; every
// ISA implementation must produce bit-identical results.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace jhbr5::simd::scalar {

inline void CopyBias(int16_t* acc, const int16_t* bias, int n) {
  for (int i = 0; i < n; ++i) acc[i] = bias[i];
}

inline void UpdateRows(int16_t* acc, int n, const int8_t* base, size_t stride,
                       const int* adds, int n_adds, const int* subs,
                       int n_subs) {
  for (int r = 0; r < n_adds; ++r) {
    const int8_t* row = base + static_cast<size_t>(adds[r]) * stride;
    for (int i = 0; i < n; ++i) {
      acc[i] = static_cast<int16_t>(acc[i] + row[i]);
    }
  }
  for (int r = 0; r < n_subs; ++r) {
    const int8_t* row = base + static_cast<size_t>(subs[r]) * stride;
    for (int i = 0; i < n; ++i) {
      acc[i] = static_cast<int16_t>(acc[i] - row[i]);
    }
  }
}

inline void PairwiseMul(const int16_t* acc, int n, int qa, int shift,
                        int16_t* out) {
  const int half = n / 2;
  for (int i = 0; i < half; ++i) {
    const int a = std::clamp<int>(acc[i], 0, qa);
    const int b = std::clamp<int>(acc[i + half], 0, qa);
    out[i] = static_cast<int16_t>((a * b) >> shift);
  }
}

inline void AccumulatePairwise(const int16_t* bias, int n, const int8_t* base,
                               size_t stride, const int* adds, int n_adds,
                               int qa, int shift, int16_t* out) {
  const int half = n / 2;
  for (int i = 0; i < half; ++i) {
    int16_t lo = bias[i];
    int16_t hi = bias[i + half];
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row = base + static_cast<size_t>(adds[r]) * stride;
      lo = static_cast<int16_t>(lo + row[i]);
      hi = static_cast<int16_t>(hi + row[i + half]);
    }
    const int a = std::clamp<int>(lo, 0, qa);
    const int b = std::clamp<int>(hi, 0, qa);
    out[i] = static_cast<int16_t>((a * b) >> shift);
  }
}

inline int32_t DotI16I16(const int16_t* a, const int16_t* b, int n) {
  int32_t sum = 0;
  for (int i = 0; i < n; ++i) sum += static_cast<int32_t>(a[i]) * b[i];
  return sum;
}

inline void DotI16I16x4(const int16_t* a, const int16_t* b0, const int16_t* b1,
                        const int16_t* b2, const int16_t* b3, int n,
                        int32_t out[4]) {
  out[0] = DotI16I16(a, b0, n);
  out[1] = DotI16I16(a, b1, n);
  out[2] = DotI16I16(a, b2, n);
  out[3] = DotI16I16(a, b3, n);
}

inline int32_t DotI16I8(const int16_t* a, const int8_t* b, int n) {
  int32_t sum = 0;
  for (int i = 0; i < n; ++i) sum += static_cast<int32_t>(a[i]) * b[i];
  return sum;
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
  out[0] = DotI16I8(a, b0, n);
  out[1] = DotI16I8(a, b1, n);
  out[2] = DotI16I8(a, b2, n);
  out[3] = DotI16I8(a, b3, n);
}

inline int32_t DotI8I8x1(const int8_t* a, const int8_t* b, int n) {
  int32_t sum = 0;
  for (int i = 0; i < n; ++i) {
    sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return sum;
}

inline void DotI8I8x4(const int8_t* a, const int8_t* b0, const int8_t* b1,
                      const int8_t* b2, const int8_t* b3, int n,
                      int32_t out[4]) {
  out[0] = DotI8I8x1(a, b0, n);
  out[1] = DotI8I8x1(a, b1, n);
  out[2] = DotI8I8x1(a, b2, n);
  out[3] = DotI8I8x1(a, b3, n);
}

inline size_t GemmPackedBytes(int N, int K) {
  return static_cast<size_t>(N) * static_cast<size_t>(K);
}

inline void PackGemmWeights(const int8_t* W, int N, int K, int8_t* packed) {
  std::memcpy(packed, W, GemmPackedBytes(N, K));
}

inline void GemmI8I8(const int8_t* A, const int8_t* W_packed, int32_t* C,
                     int B, int N, int K) {
  for (int b = 0; b < B; ++b) {
    const int8_t* a = A + static_cast<size_t>(b) * K;
    int32_t* c = C + static_cast<size_t>(b) * N;
    for (int n = 0; n < N; ++n) {
      const int8_t* w = W_packed + static_cast<size_t>(n) * K;
      int32_t sum = 0;
      for (int k = 0; k < K; ++k) {
        sum += static_cast<int32_t>(a[k]) * static_cast<int32_t>(w[k]);
      }
      c[n] = sum;
    }
  }
}

}  // namespace jhbr5::simd::scalar
