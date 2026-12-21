// JHBR5 NNUE — ARM64 NEON kernels. Semantics: see simd_scalar.h.

#pragma once

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

namespace jhbr5::simd::neon {

// A "tile" is 16 NEON q-registers of 8 int16 = 128 accumulator lanes (using
// half of AArch64's 32 vector registers, matching the 128-byte row slice of
// the AVX2 tile). Weight rows are int8, so one tile consumes 128 bytes of each
// row per pass via widening SADDW/SADDW2 and SSUBW/SSUBW2.
constexpr int kTileLanes = 128;
constexpr int kTileRegs = 16;

inline void CopyBias(int16_t* acc, const int16_t* bias, int n) {
  for (int i = 0; i < n; i += 32) {
    vst1q_s16(acc + i, vld1q_s16(bias + i));
    vst1q_s16(acc + i + 8, vld1q_s16(bias + i + 8));
    vst1q_s16(acc + i + 16, vld1q_s16(bias + i + 16));
    vst1q_s16(acc + i + 24, vld1q_s16(bias + i + 24));
  }
}

inline void UpdateRows(int16_t* acc, int n, const int8_t* base, size_t stride,
                       const int* adds, int n_adds, const int* subs,
                       int n_subs) {
  int t = 0;
  for (; t + kTileLanes <= n; t += kTileLanes) {
    int16x8_t regs[kTileRegs];
    for (int k = 0; k < kTileRegs; ++k) {
      regs[k] = vld1q_s16(acc + t + 8 * k);
    }
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row = base + static_cast<size_t>(adds[r]) * stride + t;
      for (int j = 0; j < kTileRegs / 2; ++j) {
        const int8x16_t w = vld1q_s8(row + 16 * j);
        regs[2 * j] = vaddw_s8(regs[2 * j], vget_low_s8(w));
        regs[2 * j + 1] = vaddw_high_s8(regs[2 * j + 1], w);
      }
    }
    for (int r = 0; r < n_subs; ++r) {
      const int8_t* row = base + static_cast<size_t>(subs[r]) * stride + t;
      for (int j = 0; j < kTileRegs / 2; ++j) {
        const int8x16_t w = vld1q_s8(row + 16 * j);
        regs[2 * j] = vsubw_s8(regs[2 * j], vget_low_s8(w));
        regs[2 * j + 1] = vsubw_high_s8(regs[2 * j + 1], w);
      }
    }
    for (int k = 0; k < kTileRegs; ++k) {
      vst1q_s16(acc + t + 8 * k, regs[k]);
    }
  }
  for (; t < n; t += 32) {
    int16x8_t r0 = vld1q_s16(acc + t);
    int16x8_t r1 = vld1q_s16(acc + t + 8);
    int16x8_t r2 = vld1q_s16(acc + t + 16);
    int16x8_t r3 = vld1q_s16(acc + t + 24);
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row = base + static_cast<size_t>(adds[r]) * stride + t;
      const int8x16_t w0 = vld1q_s8(row);
      const int8x16_t w1 = vld1q_s8(row + 16);
      r0 = vaddw_s8(r0, vget_low_s8(w0));
      r1 = vaddw_high_s8(r1, w0);
      r2 = vaddw_s8(r2, vget_low_s8(w1));
      r3 = vaddw_high_s8(r3, w1);
    }
    for (int r = 0; r < n_subs; ++r) {
      const int8_t* row = base + static_cast<size_t>(subs[r]) * stride + t;
      const int8x16_t w0 = vld1q_s8(row);
      const int8x16_t w1 = vld1q_s8(row + 16);
      r0 = vsubw_s8(r0, vget_low_s8(w0));
      r1 = vsubw_high_s8(r1, w0);
      r2 = vsubw_s8(r2, vget_low_s8(w1));
      r3 = vsubw_high_s8(r3, w1);
    }
    vst1q_s16(acc + t, r0);
    vst1q_s16(acc + t + 8, r1);
    vst1q_s16(acc + t + 16, r2);
    vst1q_s16(acc + t + 24, r3);
  }
}

inline void PairwiseMul(const int16_t* acc, int n, int qa, int shift,
                        int16_t* out) {
  const int half = n / 2;
  const int16x8_t zero = vdupq_n_s16(0);
  const int16x8_t qav = vdupq_n_s16(static_cast<int16_t>(qa));
  if (shift == 0) {
    for (int i = 0; i < half; i += 16) {
      const int16x8_t a0 = vmaxq_s16(vminq_s16(vld1q_s16(acc + i), qav), zero);
      const int16x8_t b0 =
          vmaxq_s16(vminq_s16(vld1q_s16(acc + half + i), qav), zero);
      const int16x8_t a1 =
          vmaxq_s16(vminq_s16(vld1q_s16(acc + i + 8), qav), zero);
      const int16x8_t b1 =
          vmaxq_s16(vminq_s16(vld1q_s16(acc + half + i + 8), qav), zero);
      // <= qa*qa = 16384, fits int16
      vst1q_s16(out + i, vmulq_s16(a0, b0));
      vst1q_s16(out + i + 8, vmulq_s16(a1, b1));
    }
  } else {
    const int16x8_t neg_shift = vdupq_n_s16(static_cast<int16_t>(-shift));
    for (int i = 0; i < half; i += 16) {
      const int16x8_t a0 = vmaxq_s16(vminq_s16(vld1q_s16(acc + i), qav), zero);
      const int16x8_t b0 =
          vmaxq_s16(vminq_s16(vld1q_s16(acc + half + i), qav), zero);
      const int16x8_t a1 =
          vmaxq_s16(vminq_s16(vld1q_s16(acc + i + 8), qav), zero);
      const int16x8_t b1 =
          vmaxq_s16(vminq_s16(vld1q_s16(acc + half + i + 8), qav), zero);
      vst1q_s16(out + i, vshlq_s16(vmulq_s16(a0, b0), neg_shift));
      vst1q_s16(out + i + 8, vshlq_s16(vmulq_s16(a1, b1), neg_shift));
    }
  }
}

inline int32_t DotI16I16(const int16_t* a, const int16_t* b, int n) {
  int32x4_t s0 = vdupq_n_s32(0);
  int32x4_t s1 = vdupq_n_s32(0);
  int32x4_t s2 = vdupq_n_s32(0);
  int32x4_t s3 = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 32) {
    const int16x8_t a0 = vld1q_s16(a + i);
    const int16x8_t b0 = vld1q_s16(b + i);
    const int16x8_t a1 = vld1q_s16(a + i + 8);
    const int16x8_t b1 = vld1q_s16(b + i + 8);
    const int16x8_t a2 = vld1q_s16(a + i + 16);
    const int16x8_t b2 = vld1q_s16(b + i + 16);
    const int16x8_t a3 = vld1q_s16(a + i + 24);
    const int16x8_t b3 = vld1q_s16(b + i + 24);
    s0 = vmlal_s16(s0, vget_low_s16(a0), vget_low_s16(b0));
    s1 = vmlal_high_s16(s1, a0, b0);
    s2 = vmlal_s16(s2, vget_low_s16(a1), vget_low_s16(b1));
    s3 = vmlal_high_s16(s3, a1, b1);
    s0 = vmlal_s16(s0, vget_low_s16(a2), vget_low_s16(b2));
    s1 = vmlal_high_s16(s1, a2, b2);
    s2 = vmlal_s16(s2, vget_low_s16(a3), vget_low_s16(b3));
    s3 = vmlal_high_s16(s3, a3, b3);
  }
  return vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
}

inline int32_t DotI16I8(const int16_t* a, const int8_t* b, int n) {
  int32x4_t s0 = vdupq_n_s32(0);
  int32x4_t s1 = vdupq_n_s32(0);
  int32x4_t s2 = vdupq_n_s32(0);
  int32x4_t s3 = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 32) {
    const int8x16_t b01 = vld1q_s8(b + i);
    const int8x16_t b23 = vld1q_s8(b + i + 16);
    const int16x8_t b0 = vmovl_s8(vget_low_s8(b01));
    const int16x8_t b1 = vmovl_high_s8(b01);
    const int16x8_t b2 = vmovl_s8(vget_low_s8(b23));
    const int16x8_t b3 = vmovl_high_s8(b23);
    const int16x8_t a0 = vld1q_s16(a + i);
    const int16x8_t a1 = vld1q_s16(a + i + 8);
    const int16x8_t a2 = vld1q_s16(a + i + 16);
    const int16x8_t a3 = vld1q_s16(a + i + 24);
    s0 = vmlal_s16(s0, vget_low_s16(a0), vget_low_s16(b0));
    s1 = vmlal_high_s16(s1, a0, b0);
    s2 = vmlal_s16(s2, vget_low_s16(a1), vget_low_s16(b1));
    s3 = vmlal_high_s16(s3, a1, b1);
    s0 = vmlal_s16(s0, vget_low_s16(a2), vget_low_s16(b2));
    s1 = vmlal_high_s16(s1, a2, b2);
    s2 = vmlal_s16(s2, vget_low_s16(a3), vget_low_s16(b3));
    s3 = vmlal_high_s16(s3, a3, b3);
  }
  return vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
}

}  // namespace jhbr5::simd::neon
