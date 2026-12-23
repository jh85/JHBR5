// JHBR5 NNUE — ARM64 NEON kernels (with optional ARMv8.2+ dotprod / i8mm).
// Semantics: see simd_scalar.h.

#pragma once

#include <arm_neon.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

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

// Fused CopyBias + UpdateRows(adds only) + PairwiseMul using dual-half tiles:
// 8 registers for [t..t+64) and 8 registers for [half+t..half+t+64) = 16 regs.
// Eliminates all intermediate accumulator loads/stores for scratch accumulators.
inline void AccumulatePairwise(const int16_t* bias, int n, const int8_t* base,
                               size_t stride, const int* adds, int n_adds,
                               int qa, int shift, int16_t* out) {
  const int half = n / 2;
  const int16x8_t zero = vdupq_n_s16(0);
  const int16x8_t qav = vdupq_n_s16(static_cast<int16_t>(qa));
  const int16x8_t neg_shift = vdupq_n_s16(static_cast<int16_t>(-shift));
  int t = 0;
  for (; t + 64 <= half; t += 64) {
    int16x8_t lo[8], hi[8];
    for (int k = 0; k < 8; ++k) {
      lo[k] = vld1q_s16(bias + t + 8 * k);
      hi[k] = vld1q_s16(bias + half + t + 8 * k);
    }
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row_lo = base + static_cast<size_t>(adds[r]) * stride + t;
      const int8_t* row_hi = row_lo + half;
      for (int j = 0; j < 4; ++j) {
        const int8x16_t wl = vld1q_s8(row_lo + 16 * j);
        const int8x16_t wh = vld1q_s8(row_hi + 16 * j);
        lo[2 * j] = vaddw_s8(lo[2 * j], vget_low_s8(wl));
        lo[2 * j + 1] = vaddw_high_s8(lo[2 * j + 1], wl);
        hi[2 * j] = vaddw_s8(hi[2 * j], vget_low_s8(wh));
        hi[2 * j + 1] = vaddw_high_s8(hi[2 * j + 1], wh);
      }
    }
    if (shift == 0) {
      for (int k = 0; k < 8; ++k) {
        const int16x8_t a = vmaxq_s16(vminq_s16(lo[k], qav), zero);
        const int16x8_t b = vmaxq_s16(vminq_s16(hi[k], qav), zero);
        vst1q_s16(out + t + 8 * k, vmulq_s16(a, b));
      }
    } else {
      for (int k = 0; k < 8; ++k) {
        const int16x8_t a = vmaxq_s16(vminq_s16(lo[k], qav), zero);
        const int16x8_t b = vmaxq_s16(vminq_s16(hi[k], qav), zero);
        vst1q_s16(out + t + 8 * k, vshlq_s16(vmulq_s16(a, b), neg_shift));
      }
    }
  }
  for (; t < half; t += 16) {
    int16x8_t lo0 = vld1q_s16(bias + t);
    int16x8_t lo1 = vld1q_s16(bias + t + 8);
    int16x8_t hi0 = vld1q_s16(bias + half + t);
    int16x8_t hi1 = vld1q_s16(bias + half + t + 8);
    for (int r = 0; r < n_adds; ++r) {
      const int8_t* row_lo = base + static_cast<size_t>(adds[r]) * stride + t;
      const int8x16_t wl = vld1q_s8(row_lo);
      const int8x16_t wh = vld1q_s8(row_lo + half);
      lo0 = vaddw_s8(lo0, vget_low_s8(wl));
      lo1 = vaddw_high_s8(lo1, wl);
      hi0 = vaddw_s8(hi0, vget_low_s8(wh));
      hi1 = vaddw_high_s8(hi1, wh);
    }
    const int16x8_t a0 = vmaxq_s16(vminq_s16(lo0, qav), zero);
    const int16x8_t b0 = vmaxq_s16(vminq_s16(hi0, qav), zero);
    const int16x8_t a1 = vmaxq_s16(vminq_s16(lo1, qav), zero);
    const int16x8_t b1 = vmaxq_s16(vminq_s16(hi1, qav), zero);
    int16x8_t p0 = vmulq_s16(a0, b0);
    int16x8_t p1 = vmulq_s16(a1, b1);
    if (shift != 0) {
      p0 = vshlq_s16(p0, neg_shift);
      p1 = vshlq_s16(p1, neg_shift);
    }
    vst1q_s16(out + t, p0);
    vst1q_s16(out + t + 8, p1);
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

// 4-row batched DotI16I16: loads `a` once per 4 weight rows (ValueNet L2).
inline void DotI16I16x4(const int16_t* a, const int16_t* b0, const int16_t* b1,
                        const int16_t* b2, const int16_t* b3, int n,
                        int32_t out[4]) {
  int32x4_t s0a = vdupq_n_s32(0), s0b = vdupq_n_s32(0);
  int32x4_t s1a = vdupq_n_s32(0), s1b = vdupq_n_s32(0);
  int32x4_t s2a = vdupq_n_s32(0), s2b = vdupq_n_s32(0);
  int32x4_t s3a = vdupq_n_s32(0), s3b = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16) {
    const int16x8_t a0 = vld1q_s16(a + i);
    const int16x8_t a1 = vld1q_s16(a + i + 8);
    const int16x4_t a0_lo = vget_low_s16(a0);
    const int16x4_t a1_lo = vget_low_s16(a1);

    const int16x8_t w00 = vld1q_s16(b0 + i);
    const int16x8_t w01 = vld1q_s16(b0 + i + 8);
    s0a = vmlal_s16(s0a, a0_lo, vget_low_s16(w00));
    s0b = vmlal_high_s16(s0b, a0, w00);
    s0a = vmlal_s16(s0a, a1_lo, vget_low_s16(w01));
    s0b = vmlal_high_s16(s0b, a1, w01);

    const int16x8_t w10 = vld1q_s16(b1 + i);
    const int16x8_t w11 = vld1q_s16(b1 + i + 8);
    s1a = vmlal_s16(s1a, a0_lo, vget_low_s16(w10));
    s1b = vmlal_high_s16(s1b, a0, w10);
    s1a = vmlal_s16(s1a, a1_lo, vget_low_s16(w11));
    s1b = vmlal_high_s16(s1b, a1, w11);

    const int16x8_t w20 = vld1q_s16(b2 + i);
    const int16x8_t w21 = vld1q_s16(b2 + i + 8);
    s2a = vmlal_s16(s2a, a0_lo, vget_low_s16(w20));
    s2b = vmlal_high_s16(s2b, a0, w20);
    s2a = vmlal_s16(s2a, a1_lo, vget_low_s16(w21));
    s2b = vmlal_high_s16(s2b, a1, w21);

    const int16x8_t w30 = vld1q_s16(b3 + i);
    const int16x8_t w31 = vld1q_s16(b3 + i + 8);
    s3a = vmlal_s16(s3a, a0_lo, vget_low_s16(w30));
    s3b = vmlal_high_s16(s3b, a0, w30);
    s3a = vmlal_s16(s3a, a1_lo, vget_low_s16(w31));
    s3b = vmlal_high_s16(s3b, a1, w31);
  }
  out[0] = vaddvq_s32(vaddq_s32(s0a, s0b));
  out[1] = vaddvq_s32(vaddq_s32(s1a, s1b));
  out[2] = vaddvq_s32(vaddq_s32(s2a, s2b));
  out[3] = vaddvq_s32(vaddq_s32(s3a, s3b));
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

// Bit-exact PolicyNet hidden packing + batched readout:
// Policy hidden values satisfy 0 <= a[i] <= 4096 (<= 16383 = 14 bits), so
// a[i] == (a[i] & 0x7F) + 128 * (a[i] >> 7) with both halves in [0, 127],
// fitting signed int8_t with zero loss.
// Packed layout: each 8 elements become one 16-byte block [lo[0..7], hi[0..7]],
// directly matching SMMLA's 2x8 int8 LHS matrix (and unpackable for SDOT).
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)

inline void PackPolicyHidden(const int16_t* a, int n, int8_t* packed) {
  const int16x8_t mask = vdupq_n_s16(0x7F);
  for (int i = 0; i < n; i += 16) {
    const int16x8_t v0 = vld1q_s16(a + i);
    const int16x8_t v1 = vld1q_s16(a + i + 8);
    const int8x8_t lo0 = vmovn_s16(vandq_s16(v0, mask));
    const int8x8_t hi0 = vmovn_s16(vshrq_n_s16(v0, 7));
    const int8x8_t lo1 = vmovn_s16(vandq_s16(v1, mask));
    const int8x8_t hi1 = vmovn_s16(vshrq_n_s16(v1, 7));
    vst1q_s8(packed + 2 * i, vcombine_s8(lo0, hi0));
    vst1q_s8(packed + 2 * i + 16, vcombine_s8(lo1, hi1));
  }
}

inline int32_t DotPolicyHiddenx1(const int16_t* /*a*/, const int8_t* packed,
                                 const int8_t* b, int n) {
  int32x4_t s_lo0 = vdupq_n_s32(0), s_hi0 = vdupq_n_s32(0);
  int32x4_t s_lo1 = vdupq_n_s32(0), s_hi1 = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 32) {
    const int64x2_t p0 = vreinterpretq_s64_s8(vld1q_s8(packed + 2 * i));
    const int64x2_t p1 = vreinterpretq_s64_s8(vld1q_s8(packed + 2 * i + 16));
    const int64x2_t p2 = vreinterpretq_s64_s8(vld1q_s8(packed + 2 * i + 32));
    const int64x2_t p3 = vreinterpretq_s64_s8(vld1q_s8(packed + 2 * i + 48));
    const int8x16_t lo0 = vreinterpretq_s8_s64(vzip1q_s64(p0, p1));
    const int8x16_t hi0 = vreinterpretq_s8_s64(vzip2q_s64(p0, p1));
    const int8x16_t lo1 = vreinterpretq_s8_s64(vzip1q_s64(p2, p3));
    const int8x16_t hi1 = vreinterpretq_s8_s64(vzip2q_s64(p2, p3));
    const int8x16_t w0 = vld1q_s8(b + i);
    const int8x16_t w1 = vld1q_s8(b + i + 16);
    s_lo0 = vdotq_s32(s_lo0, lo0, w0);
    s_hi0 = vdotq_s32(s_hi0, hi0, w0);
    s_lo1 = vdotq_s32(s_lo1, lo1, w1);
    s_hi1 = vdotq_s32(s_hi1, hi1, w1);
  }
  const int32_t lo = vaddvq_s32(vaddq_s32(s_lo0, s_lo1));
  const int32_t hi = vaddvq_s32(vaddq_s32(s_hi0, s_hi1));
  return lo + hi * 128;
}

#if defined(__ARM_FEATURE_MATMUL_INT8)

// 4-move batched exact readout via ARMv8.6 i8mm SMMLA (32 int8 MACs/instr):
// Each SMMLA multiplies 2x8 [lo, hi] against 8x2 [w_even, w_odd] into a 2x2
// int32 accumulator [lo.w_even, lo.w_odd, hi.w_even, hi.w_odd].
inline void DotPolicyHiddenx4(const int16_t* /*a*/, const int8_t* packed,
                              const int8_t* b0, const int8_t* b1,
                              const int8_t* b2, const int8_t* b3, int n,
                              int32_t out[4]) {
  int32x4_t acc01_0 = vdupq_n_s32(0), acc01_1 = vdupq_n_s32(0);
  int32x4_t acc23_0 = vdupq_n_s32(0), acc23_1 = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16) {
    const int8x16_t lhs0 = vld1q_s8(packed + 2 * i);
    const int8x16_t lhs1 = vld1q_s8(packed + 2 * i + 16);

    const int64x2_t w0 = vreinterpretq_s64_s8(vld1q_s8(b0 + i));
    const int64x2_t w1 = vreinterpretq_s64_s8(vld1q_s8(b1 + i));
    const int64x2_t w2 = vreinterpretq_s64_s8(vld1q_s8(b2 + i));
    const int64x2_t w3 = vreinterpretq_s64_s8(vld1q_s8(b3 + i));

    const int8x16_t rhs01_0 = vreinterpretq_s8_s64(vzip1q_s64(w0, w1));
    const int8x16_t rhs01_1 = vreinterpretq_s8_s64(vzip2q_s64(w0, w1));
    const int8x16_t rhs23_0 = vreinterpretq_s8_s64(vzip1q_s64(w2, w3));
    const int8x16_t rhs23_1 = vreinterpretq_s8_s64(vzip2q_s64(w2, w3));

    acc01_0 = vmmlaq_s32(acc01_0, lhs0, rhs01_0);
    acc01_1 = vmmlaq_s32(acc01_1, lhs1, rhs01_1);
    acc23_0 = vmmlaq_s32(acc23_0, lhs0, rhs23_0);
    acc23_1 = vmmlaq_s32(acc23_1, lhs1, rhs23_1);
  }
  const int32x4_t s01 = vaddq_s32(acc01_0, acc01_1);
  const int32x4_t s23 = vaddq_s32(acc23_0, acc23_1);
  out[0] = vgetq_lane_s32(s01, 0) + vgetq_lane_s32(s01, 2) * 128;
  out[1] = vgetq_lane_s32(s01, 1) + vgetq_lane_s32(s01, 3) * 128;
  out[2] = vgetq_lane_s32(s23, 0) + vgetq_lane_s32(s23, 2) * 128;
  out[3] = vgetq_lane_s32(s23, 1) + vgetq_lane_s32(s23, 3) * 128;
}

#else  // __ARM_FEATURE_DOTPROD without i8mm

inline void DotPolicyHiddenx4(const int16_t* /*a*/, const int8_t* packed,
                              const int8_t* b0, const int8_t* b1,
                              const int8_t* b2, const int8_t* b3, int n,
                              int32_t out[4]) {
  int32x4_t lo0 = vdupq_n_s32(0), hi0 = vdupq_n_s32(0);
  int32x4_t lo1 = vdupq_n_s32(0), hi1 = vdupq_n_s32(0);
  int32x4_t lo2 = vdupq_n_s32(0), hi2 = vdupq_n_s32(0);
  int32x4_t lo3 = vdupq_n_s32(0), hi3 = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16) {
    const int64x2_t p0 = vreinterpretq_s64_s8(vld1q_s8(packed + 2 * i));
    const int64x2_t p1 = vreinterpretq_s64_s8(vld1q_s8(packed + 2 * i + 16));
    const int8x16_t alo = vreinterpretq_s8_s64(vzip1q_s64(p0, p1));
    const int8x16_t ahi = vreinterpretq_s8_s64(vzip2q_s64(p0, p1));
    const int8x16_t w0 = vld1q_s8(b0 + i);
    const int8x16_t w1 = vld1q_s8(b1 + i);
    const int8x16_t w2 = vld1q_s8(b2 + i);
    const int8x16_t w3 = vld1q_s8(b3 + i);
    lo0 = vdotq_s32(lo0, alo, w0);
    hi0 = vdotq_s32(hi0, ahi, w0);
    lo1 = vdotq_s32(lo1, alo, w1);
    hi1 = vdotq_s32(hi1, ahi, w1);
    lo2 = vdotq_s32(lo2, alo, w2);
    hi2 = vdotq_s32(hi2, ahi, w2);
    lo3 = vdotq_s32(lo3, alo, w3);
    hi3 = vdotq_s32(hi3, ahi, w3);
  }
  out[0] = vaddvq_s32(lo0) + vaddvq_s32(hi0) * 128;
  out[1] = vaddvq_s32(lo1) + vaddvq_s32(hi1) * 128;
  out[2] = vaddvq_s32(lo2) + vaddvq_s32(hi2) * 128;
  out[3] = vaddvq_s32(lo3) + vaddvq_s32(hi3) * 128;
}

#endif  // __ARM_FEATURE_MATMUL_INT8

#else  // Base ARMv8.0 NEON (no dotprod/i8mm)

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
  int32x4_t s0a = vdupq_n_s32(0), s0b = vdupq_n_s32(0);
  int32x4_t s1a = vdupq_n_s32(0), s1b = vdupq_n_s32(0);
  int32x4_t s2a = vdupq_n_s32(0), s2b = vdupq_n_s32(0);
  int32x4_t s3a = vdupq_n_s32(0), s3b = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16) {
    const int16x8_t a0 = vld1q_s16(a + i);
    const int16x8_t a1 = vld1q_s16(a + i + 8);
    const int16x4_t a0_lo = vget_low_s16(a0);
    const int16x4_t a1_lo = vget_low_s16(a1);

    const int8x16_t r0 = vld1q_s8(b0 + i);
    const int16x8_t w00 = vmovl_s8(vget_low_s8(r0));
    const int16x8_t w01 = vmovl_high_s8(r0);
    s0a = vmlal_s16(s0a, a0_lo, vget_low_s16(w00));
    s0b = vmlal_high_s16(s0b, a0, w00);
    s0a = vmlal_s16(s0a, a1_lo, vget_low_s16(w01));
    s0b = vmlal_high_s16(s0b, a1, w01);

    const int8x16_t r1 = vld1q_s8(b1 + i);
    const int16x8_t w10 = vmovl_s8(vget_low_s8(r1));
    const int16x8_t w11 = vmovl_high_s8(r1);
    s1a = vmlal_s16(s1a, a0_lo, vget_low_s16(w10));
    s1b = vmlal_high_s16(s1b, a0, w10);
    s1a = vmlal_s16(s1a, a1_lo, vget_low_s16(w11));
    s1b = vmlal_high_s16(s1b, a1, w11);

    const int8x16_t r2 = vld1q_s8(b2 + i);
    const int16x8_t w20 = vmovl_s8(vget_low_s8(r2));
    const int16x8_t w21 = vmovl_high_s8(r2);
    s2a = vmlal_s16(s2a, a0_lo, vget_low_s16(w20));
    s2b = vmlal_high_s16(s2b, a0, w20);
    s2a = vmlal_s16(s2a, a1_lo, vget_low_s16(w21));
    s2b = vmlal_high_s16(s2b, a1, w21);

    const int8x16_t r3 = vld1q_s8(b3 + i);
    const int16x8_t w30 = vmovl_s8(vget_low_s8(r3));
    const int16x8_t w31 = vmovl_high_s8(r3);
    s3a = vmlal_s16(s3a, a0_lo, vget_low_s16(w30));
    s3b = vmlal_high_s16(s3b, a0, w30);
    s3a = vmlal_s16(s3a, a1_lo, vget_low_s16(w31));
    s3b = vmlal_high_s16(s3b, a1, w31);
  }
  out[0] = vaddvq_s32(vaddq_s32(s0a, s0b));
  out[1] = vaddvq_s32(vaddq_s32(s1a, s1b));
  out[2] = vaddvq_s32(vaddq_s32(s2a, s2b));
  out[3] = vaddvq_s32(vaddq_s32(s3a, s3b));
}

#endif

// Exact int8 x int8 dot products (n % 16 == 0) for MB4 PolicyNet readout and
// single-vector INT8 matvec.
#if defined(__ARM_FEATURE_DOTPROD)

inline int32_t DotI8I8x1(const int8_t* a, const int8_t* b, int n) {
  int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = vdotq_s32(s0, vld1q_s8(a + i), vld1q_s8(b + i));
    s1 = vdotq_s32(s1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
  }
  for (; i < n; i += 16) {
    s0 = vdotq_s32(s0, vld1q_s8(a + i), vld1q_s8(b + i));
  }
  return vaddvq_s32(vaddq_s32(s0, s1));
}

inline void DotI8I8x4(const int8_t* a, const int8_t* b0, const int8_t* b1,
                      const int8_t* b2, const int8_t* b3, int n,
                      int32_t out[4]) {
  int32x4_t s0a = vdupq_n_s32(0), s0b = vdupq_n_s32(0);
  int32x4_t s1a = vdupq_n_s32(0), s1b = vdupq_n_s32(0);
  int32x4_t s2a = vdupq_n_s32(0), s2b = vdupq_n_s32(0);
  int32x4_t s3a = vdupq_n_s32(0), s3b = vdupq_n_s32(0);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    const int8x16_t a0 = vld1q_s8(a + i);
    const int8x16_t a1 = vld1q_s8(a + i + 16);
    s0a = vdotq_s32(s0a, a0, vld1q_s8(b0 + i));
    s1a = vdotq_s32(s1a, a0, vld1q_s8(b1 + i));
    s2a = vdotq_s32(s2a, a0, vld1q_s8(b2 + i));
    s3a = vdotq_s32(s3a, a0, vld1q_s8(b3 + i));
    s0b = vdotq_s32(s0b, a1, vld1q_s8(b0 + i + 16));
    s1b = vdotq_s32(s1b, a1, vld1q_s8(b1 + i + 16));
    s2b = vdotq_s32(s2b, a1, vld1q_s8(b2 + i + 16));
    s3b = vdotq_s32(s3b, a1, vld1q_s8(b3 + i + 16));
  }
  for (; i < n; i += 16) {
    const int8x16_t av = vld1q_s8(a + i);
    s0a = vdotq_s32(s0a, av, vld1q_s8(b0 + i));
    s1a = vdotq_s32(s1a, av, vld1q_s8(b1 + i));
    s2a = vdotq_s32(s2a, av, vld1q_s8(b2 + i));
    s3a = vdotq_s32(s3a, av, vld1q_s8(b3 + i));
  }
  out[0] = vaddvq_s32(vaddq_s32(s0a, s0b));
  out[1] = vaddvq_s32(vaddq_s32(s1a, s1b));
  out[2] = vaddvq_s32(vaddq_s32(s2a, s2b));
  out[3] = vaddvq_s32(vaddq_s32(s3a, s3b));
}

// High-ILP 8-row int8 x int8 matvec (N % 8 == 0, K % 16 == 0): saturates
// wide ARMv9 NEON SDOT pipelines (e.g. 4x128b on Snapdragon X2 Oryon) while
// halving activation loads vs 4-row DotI8I8x4. Bit-exact with scalar::GemmI8I8.
inline void MatVecI8I8(const int8_t* A, const int8_t* W, int32_t* C,
                       int N, int K) {
  int n = 0;
  for (; n + 8 <= N; n += 8) {
    const int8_t* w0 = W + static_cast<size_t>(n + 0) * K;
    const int8_t* w1 = W + static_cast<size_t>(n + 1) * K;
    const int8_t* w2 = W + static_cast<size_t>(n + 2) * K;
    const int8_t* w3 = W + static_cast<size_t>(n + 3) * K;
    const int8_t* w4 = W + static_cast<size_t>(n + 4) * K;
    const int8_t* w5 = W + static_cast<size_t>(n + 5) * K;
    const int8_t* w6 = W + static_cast<size_t>(n + 6) * K;
    const int8_t* w7 = W + static_cast<size_t>(n + 7) * K;
    int32x4_t s0a = vdupq_n_s32(0), s0b = vdupq_n_s32(0);
    int32x4_t s1a = vdupq_n_s32(0), s1b = vdupq_n_s32(0);
    int32x4_t s2a = vdupq_n_s32(0), s2b = vdupq_n_s32(0);
    int32x4_t s3a = vdupq_n_s32(0), s3b = vdupq_n_s32(0);
    int32x4_t s4a = vdupq_n_s32(0), s4b = vdupq_n_s32(0);
    int32x4_t s5a = vdupq_n_s32(0), s5b = vdupq_n_s32(0);
    int32x4_t s6a = vdupq_n_s32(0), s6b = vdupq_n_s32(0);
    int32x4_t s7a = vdupq_n_s32(0), s7b = vdupq_n_s32(0);
    int k = 0;
    for (; k + 32 <= K; k += 32) {
      const int8x16_t a0 = vld1q_s8(A + k);
      const int8x16_t a1 = vld1q_s8(A + k + 16);
      s0a = vdotq_s32(s0a, a0, vld1q_s8(w0 + k));
      s1a = vdotq_s32(s1a, a0, vld1q_s8(w1 + k));
      s2a = vdotq_s32(s2a, a0, vld1q_s8(w2 + k));
      s3a = vdotq_s32(s3a, a0, vld1q_s8(w3 + k));
      s4a = vdotq_s32(s4a, a0, vld1q_s8(w4 + k));
      s5a = vdotq_s32(s5a, a0, vld1q_s8(w5 + k));
      s6a = vdotq_s32(s6a, a0, vld1q_s8(w6 + k));
      s7a = vdotq_s32(s7a, a0, vld1q_s8(w7 + k));
      s0b = vdotq_s32(s0b, a1, vld1q_s8(w0 + k + 16));
      s1b = vdotq_s32(s1b, a1, vld1q_s8(w1 + k + 16));
      s2b = vdotq_s32(s2b, a1, vld1q_s8(w2 + k + 16));
      s3b = vdotq_s32(s3b, a1, vld1q_s8(w3 + k + 16));
      s4b = vdotq_s32(s4b, a1, vld1q_s8(w4 + k + 16));
      s5b = vdotq_s32(s5b, a1, vld1q_s8(w5 + k + 16));
      s6b = vdotq_s32(s6b, a1, vld1q_s8(w6 + k + 16));
      s7b = vdotq_s32(s7b, a1, vld1q_s8(w7 + k + 16));
    }
    for (; k < K; k += 16) {
      const int8x16_t a0 = vld1q_s8(A + k);
      s0a = vdotq_s32(s0a, a0, vld1q_s8(w0 + k));
      s1a = vdotq_s32(s1a, a0, vld1q_s8(w1 + k));
      s2a = vdotq_s32(s2a, a0, vld1q_s8(w2 + k));
      s3a = vdotq_s32(s3a, a0, vld1q_s8(w3 + k));
      s4a = vdotq_s32(s4a, a0, vld1q_s8(w4 + k));
      s5a = vdotq_s32(s5a, a0, vld1q_s8(w5 + k));
      s6a = vdotq_s32(s6a, a0, vld1q_s8(w6 + k));
      s7a = vdotq_s32(s7a, a0, vld1q_s8(w7 + k));
    }
    const int32x4_t r0 = vaddq_s32(s0a, s0b);
    const int32x4_t r1 = vaddq_s32(s1a, s1b);
    const int32x4_t r2 = vaddq_s32(s2a, s2b);
    const int32x4_t r3 = vaddq_s32(s3a, s3b);
    const int32x4_t r4 = vaddq_s32(s4a, s4b);
    const int32x4_t r5 = vaddq_s32(s5a, s5b);
    const int32x4_t r6 = vaddq_s32(s6a, s6b);
    const int32x4_t r7 = vaddq_s32(s7a, s7b);
    const int32x4_t p01 = vpaddq_s32(r0, r1);
    const int32x4_t p23 = vpaddq_s32(r2, r3);
    const int32x4_t p45 = vpaddq_s32(r4, r5);
    const int32x4_t p67 = vpaddq_s32(r6, r7);
    vst1q_s32(C + n + 0, vpaddq_s32(p01, p23));
    vst1q_s32(C + n + 4, vpaddq_s32(p45, p67));
  }
  for (; n + 4 <= N; n += 4) {
    DotI8I8x4(A,
              W + static_cast<size_t>(n + 0) * K,
              W + static_cast<size_t>(n + 1) * K,
              W + static_cast<size_t>(n + 2) * K,
              W + static_cast<size_t>(n + 3) * K,
              K, C + n);
  }
}

#else

inline int32_t DotI8I8x1(const int8_t* a, const int8_t* b, int n) {
  int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16) {
    const int8x16_t av = vld1q_s8(a + i);
    const int8x16_t bv = vld1q_s8(b + i);
    s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(av), vget_low_s8(bv)));
    s1 = vpadalq_s16(s1, vmull_high_s8(av, bv));
  }
  return vaddvq_s32(vaddq_s32(s0, s1));
}

inline void DotI8I8x4(const int8_t* a, const int8_t* b0, const int8_t* b1,
                      const int8_t* b2, const int8_t* b3, int n,
                      int32_t out[4]) {
  out[0] = DotI8I8x1(a, b0, n);
  out[1] = DotI8I8x1(a, b1, n);
  out[2] = DotI8I8x1(a, b2, n);
  out[3] = DotI8I8x1(a, b3, n);
}

inline void MatVecI8I8(const int8_t* A, const int8_t* W, int32_t* C,
                       int N, int K) {
  for (int n = 0; n < N; ++n) {
    C[n] = DotI8I8x1(A, W + static_cast<size_t>(n) * K, K);
  }
}

#endif

// Byte-level K-major packing W[N][K] -> Wt[K][N] for NNZ-sparse B=1 matvec.
// After PairwiseMul/SCReLU, ~85-89% of int8 activations in [0, 127] are zero
// (vs ~58-64% for 4-byte chunks). Skipping zero bytes cuts L2/SLC weight reads
// by 3-9x. Because A[k] in [0, 127] and W[k][n] in [-128, 127], the sum of any
// two products lies in [-32512, +32258], strictly inside int16_t with zero
// overflow and bit-exact parity with scalar::GemmI8I8.
inline void PackSparseU8Weights(const int8_t* W, int N, int K, int8_t* dst) {
  for (int k = 0; k < K; ++k) {
    int8_t* out = dst + static_cast<size_t>(k) * N;
    for (int n = 0; n < N; ++n) {
      out[n] = W[static_cast<size_t>(n) * K + k];
    }
  }
}

inline int ExtractNnzBytes(const int8_t* A, int K, uint16_t* idx) {
  int nnz = 0;
  for (int k = 0; k < K; k += 16) {
    uint64_t lo, hi;
    std::memcpy(&lo, A + k, 8);
    std::memcpy(&hi, A + k + 8, 8);
    if ((lo | hi) == 0) continue;
    if (lo) {
      for (int i = 0; i < 8; ++i) {
        if (A[k + i]) idx[nnz++] = static_cast<uint16_t>(k + i);
      }
    }
    if (hi) {
      for (int i = 8; i < 16; ++i) {
        if (A[k + i]) idx[nnz++] = static_cast<uint16_t>(k + i);
      }
    }
  }
  return nnz;
}

inline void MatVecSparseU8(const int8_t* A, const int8_t* Wt, int32_t* C,
                           int N, int K) {
  constexpr int kMaxStackK = 4096;
  uint16_t stack_idx[kMaxStackK];
  uint16_t* nnz_idx = stack_idx;
  std::vector<uint16_t> heap_idx;
  if (K > kMaxStackK) {
    heap_idx.resize(static_cast<size_t>(K));
    nnz_idx = heap_idx.data();
  }
  const int nnz = ExtractNnzBytes(A, K, nnz_idx);
  std::memset(C, 0, static_cast<size_t>(N) * sizeof(int32_t));
  const size_t stride = static_cast<size_t>(N);
  int m = 0;
  for (; m + 4 <= nnz; m += 4) {
    const int k0 = nnz_idx[m + 0];
    const int k1 = nnz_idx[m + 1];
    const int k2 = nnz_idx[m + 2];
    const int k3 = nnz_idx[m + 3];
    const int8x16_t av0 = vdupq_n_s8(A[k0]);
    const int8x16_t av1 = vdupq_n_s8(A[k1]);
    const int8x16_t av2 = vdupq_n_s8(A[k2]);
    const int8x16_t av3 = vdupq_n_s8(A[k3]);
    const int8x8_t av0l = vget_low_s8(av0);
    const int8x8_t av1l = vget_low_s8(av1);
    const int8x8_t av2l = vget_low_s8(av2);
    const int8x8_t av3l = vget_low_s8(av3);
    const int8_t* w0 = Wt + static_cast<size_t>(k0) * stride;
    const int8_t* w1 = Wt + static_cast<size_t>(k1) * stride;
    const int8_t* w2 = Wt + static_cast<size_t>(k2) * stride;
    const int8_t* w3 = Wt + static_cast<size_t>(k3) * stride;
    for (int n = 0; n < N; n += 16) {
      int32x4_t c0 = vld1q_s32(C + n + 0);
      int32x4_t c1 = vld1q_s32(C + n + 4);
      int32x4_t c2 = vld1q_s32(C + n + 8);
      int32x4_t c3 = vld1q_s32(C + n + 12);

      const int8x16_t r0 = vld1q_s8(w0 + n);
      const int8x16_t r1 = vld1q_s8(w1 + n);
      int16x8_t p0l = vmull_s8(av0l, vget_low_s8(r0));
      int16x8_t p0h = vmull_high_s8(av0, r0);
      p0l = vmlal_s8(p0l, av1l, vget_low_s8(r1));
      p0h = vmlal_high_s8(p0h, av1, r1);
      c0 = vaddw_s16(c0, vget_low_s16(p0l));
      c1 = vaddw_high_s16(c1, p0l);
      c2 = vaddw_s16(c2, vget_low_s16(p0h));
      c3 = vaddw_high_s16(c3, p0h);

      const int8x16_t r2 = vld1q_s8(w2 + n);
      const int8x16_t r3 = vld1q_s8(w3 + n);
      int16x8_t p1l = vmull_s8(av2l, vget_low_s8(r2));
      int16x8_t p1h = vmull_high_s8(av2, r2);
      p1l = vmlal_s8(p1l, av3l, vget_low_s8(r3));
      p1h = vmlal_high_s8(p1h, av3, r3);
      c0 = vaddw_s16(c0, vget_low_s16(p1l));
      c1 = vaddw_high_s16(c1, p1l);
      c2 = vaddw_s16(c2, vget_low_s16(p1h));
      c3 = vaddw_high_s16(c3, p1h);

      vst1q_s32(C + n + 0, c0);
      vst1q_s32(C + n + 4, c1);
      vst1q_s32(C + n + 8, c2);
      vst1q_s32(C + n + 12, c3);
    }
  }
  for (; m < nnz; ++m) {
    const int k0 = nnz_idx[m];
    const int8x16_t av0 = vdupq_n_s8(A[k0]);
    const int8x8_t av0l = vget_low_s8(av0);
    const int8_t* w0 = Wt + static_cast<size_t>(k0) * stride;
    for (int n = 0; n < N; n += 16) {
      const int8x16_t r0 = vld1q_s8(w0 + n);
      const int16x8_t pl = vmull_s8(av0l, vget_low_s8(r0));
      const int16x8_t ph = vmull_high_s8(av0, r0);
      vst1q_s32(C + n + 0, vaddw_s16(vld1q_s32(C + n + 0), vget_low_s16(pl)));
      vst1q_s32(C + n + 4, vaddw_high_s16(vld1q_s32(C + n + 4), pl));
      vst1q_s32(C + n + 8, vaddw_s16(vld1q_s32(C + n + 8), vget_low_s16(ph)));
      vst1q_s32(C + n + 12, vaddw_high_s16(vld1q_s32(C + n + 12), ph));
    }
  }
}

// Batched INT8 GEMM fallback for ARM64 without SME (neon-i8mm / dotprod / neon).
inline size_t GemmPackedBytes(int N, int K) {
  return static_cast<size_t>(N) * static_cast<size_t>(K);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)

inline void PackGemmWeights(const int8_t* W, int N, int K, int8_t* packed) {
  const int k_blocks = K / 8;
  for (int n = 0; n < N; n += 2) {
    const int8_t* r0 = W + static_cast<size_t>(n) * K;
    const int8_t* r1 = W + static_cast<size_t>(n + 1) * K;
    int8_t* dst = packed + static_cast<size_t>(n / 2) * k_blocks * 16;
    for (int kb = 0; kb < k_blocks; ++kb) {
      std::memcpy(dst + kb * 16 + 0, r0 + kb * 8, 8);
      std::memcpy(dst + kb * 16 + 8, r1 + kb * 8, 8);
    }
  }
}

inline void GemmI8I8(const int8_t* A, const int8_t* W_packed, int32_t* C,
                     int B, int N, int K) {
  const int k_blocks = K / 8;
  constexpr int kStackMaxK = 4096;
  alignas(64) int8_t stack_a[2 * kStackMaxK];
  int8_t* a_pair = stack_a;
  if (K > kStackMaxK) {
    thread_local std::vector<int8_t> heap_a;
    heap_a.resize(static_cast<size_t>(2) * K);
    a_pair = heap_a.data();
  }

  for (int b = 0; b < B; b += 2) {
    const bool has_b1 = (b + 1 < B);
    const int8_t* a0 = A + static_cast<size_t>(b) * K;
    const int8_t* a1 = has_b1 ? (A + static_cast<size_t>(b + 1) * K) : nullptr;
    for (int kb = 0; kb < k_blocks; ++kb) {
      std::memcpy(a_pair + kb * 16, a0 + kb * 8, 8);
      if (has_b1) {
        std::memcpy(a_pair + kb * 16 + 8, a1 + kb * 8, 8);
      } else {
        std::memset(a_pair + kb * 16 + 8, 0, 8);
      }
    }
    int32_t* c0 = C + static_cast<size_t>(b) * N;
    int32_t* c1 = has_b1 ? (C + static_cast<size_t>(b + 1) * N) : nullptr;
    for (int n = 0; n < N; n += 4) {
      const int8_t* w0 = W_packed + static_cast<size_t>(n / 2) * k_blocks * 16;
      const int8_t* w1 = W_packed + static_cast<size_t>(n / 2 + 1) * k_blocks * 16;
      int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
      for (int kb = 0; kb < k_blocks; ++kb) {
        const int8x16_t av = vld1q_s8(a_pair + kb * 16);
        acc0 = vmmlaq_s32(acc0, av, vld1q_s8(w0 + kb * 16));
        acc1 = vmmlaq_s32(acc1, av, vld1q_s8(w1 + kb * 16));
      }
      c0[n + 0] = vgetq_lane_s32(acc0, 0);
      c0[n + 1] = vgetq_lane_s32(acc0, 1);
      c0[n + 2] = vgetq_lane_s32(acc1, 0);
      c0[n + 3] = vgetq_lane_s32(acc1, 1);
      if (has_b1) {
        c1[n + 0] = vgetq_lane_s32(acc0, 2);
        c1[n + 1] = vgetq_lane_s32(acc0, 3);
        c1[n + 2] = vgetq_lane_s32(acc1, 2);
        c1[n + 3] = vgetq_lane_s32(acc1, 3);
      }
    }
  }
}

#elif defined(__ARM_FEATURE_DOTPROD)

inline void PackGemmWeights(const int8_t* W, int N, int K, int8_t* packed) {
  std::memcpy(packed, W, GemmPackedBytes(N, K));
}

inline void GemmI8I8(const int8_t* A, const int8_t* W_packed, int32_t* C,
                     int B, int N, int K) {
  for (int b = 0; b < B; ++b) {
    const int8_t* a = A + static_cast<size_t>(b) * K;
    int32_t* c = C + static_cast<size_t>(b) * N;
    for (int n = 0; n < N; n += 4) {
      const int8_t* w0 = W_packed + static_cast<size_t>(n + 0) * K;
      const int8_t* w1 = W_packed + static_cast<size_t>(n + 1) * K;
      const int8_t* w2 = W_packed + static_cast<size_t>(n + 2) * K;
      const int8_t* w3 = W_packed + static_cast<size_t>(n + 3) * K;
      int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
      int32x4_t s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
      for (int k = 0; k < K; k += 16) {
        const int8x16_t av = vld1q_s8(a + k);
        s0 = vdotq_s32(s0, av, vld1q_s8(w0 + k));
        s1 = vdotq_s32(s1, av, vld1q_s8(w1 + k));
        s2 = vdotq_s32(s2, av, vld1q_s8(w2 + k));
        s3 = vdotq_s32(s3, av, vld1q_s8(w3 + k));
      }
      c[n + 0] = vaddvq_s32(s0);
      c[n + 1] = vaddvq_s32(s1);
      c[n + 2] = vaddvq_s32(s2);
      c[n + 3] = vaddvq_s32(s3);
    }
  }
}

#else  // Base ARMv8.0 NEON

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
      int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
      for (int k = 0; k < K; k += 16) {
        const int8x16_t av = vld1q_s8(a + k);
        const int8x16_t wv = vld1q_s8(w + k);
        const int16x8_t p0 = vmull_s8(vget_low_s8(av), vget_low_s8(wv));
        const int16x8_t p1 = vmull_high_s8(av, wv);
        s0 = vpadalq_s16(s0, p0);
        s1 = vpadalq_s16(s1, p1);
      }
      c[n] = vaddvq_s32(vaddq_s32(s0, s1));
    }
  }
}

#endif

}  // namespace jhbr5::simd::neon
