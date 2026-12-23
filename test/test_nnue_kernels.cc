// Scalar reference vs ISA kernels: results must be bit-identical.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "nnue/aligned.h"
#include "nnue/simd.h"

namespace {

struct Rng {
  uint64_t s;
  uint64_t Next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  int Int(int lo, int hi) { return lo + static_cast<int>(Next() % (hi - lo + 1)); }
};

int failures = 0;

void Check(bool ok, const char* what, int n, int seed) {
  if (!ok) {
    std::printf("FAIL %s n=%d seed=%d\n", what, n, seed);
    ++failures;
  }
}

void RunCase(int n, int seed) {
  using namespace jhbr5;
  Rng rng{static_cast<uint64_t>(seed) * 1000003ULL + n};
  const int rows = 64;
  nnue::AlignedBuffer<int8_t> base(static_cast<size_t>(rows) * n);
  nnue::AlignedBuffer<int16_t> bias(n), acc_s(n), acc_v(n), out_s(n / 2), out_v(n / 2), b16(n);
  for (size_t i = 0; i < base.size(); ++i) base[i] = static_cast<int8_t>(rng.Int(-128, 127));
  for (int i = 0; i < n; ++i) {
    bias[i] = static_cast<int16_t>(rng.Int(-2000, 2000));
    b16[i] = static_cast<int16_t>(rng.Int(-32768, 32767));
  }
  std::vector<int> adds(20), subs(17);
  for (int& a : adds) a = rng.Int(0, rows - 1);
  for (int& s : subs) s = rng.Int(0, rows - 1);

  simd::force_scalar = true;
  simd::CopyBias(acc_s.data(), bias.data(), n);
  simd::UpdateRows(acc_s.data(), n, base.data(), n, adds.data(), 20, subs.data(), 17);
  simd::force_scalar = false;
  simd::CopyBias(acc_v.data(), bias.data(), n);
  simd::UpdateRows(acc_v.data(), n, base.data(), n, adds.data(), 20, subs.data(), 17);
  Check(std::memcmp(acc_s.data(), acc_v.data(), n * 2) == 0, "UpdateRows", n, seed);

  for (int shift : {0, 2}) {
    simd::force_scalar = true;
    simd::PairwiseMul(acc_s.data(), n, 128, shift, out_s.data());
    simd::force_scalar = false;
    simd::PairwiseMul(acc_s.data(), n, 128, shift, out_v.data());
    Check(std::memcmp(out_s.data(), out_v.data(), n) == 0, "PairwiseMul", n, seed);

    simd::force_scalar = true;
    simd::AccumulatePairwise(bias.data(), n, base.data(), n, adds.data(), 20, 128, shift, out_s.data());
    simd::force_scalar = false;
    simd::AccumulatePairwise(bias.data(), n, base.data(), n, adds.data(), 20, 128, shift, out_v.data());
    Check(std::memcmp(out_s.data(), out_v.data(), n) == 0, "AccumulatePairwise", n, seed);
  }

  simd::force_scalar = true;
  const int32_t d1 = simd::DotI16I16(acc_s.data(), b16.data(), n);
  const int32_t d2 = simd::DotI16I8(acc_s.data(), base.data(), n);
  simd::force_scalar = false;
  Check(simd::DotI16I16(acc_s.data(), b16.data(), n) == d1, "DotI16I16", n, seed);
  Check(simd::DotI16I8(acc_s.data(), base.data(), n) == d2, "DotI16I8", n, seed);

  // 4-row batched DotI16I16x4
  nnue::AlignedBuffer<int16_t> b16_4(static_cast<size_t>(4) * n);
  for (size_t i = 0; i < b16_4.size(); ++i) b16_4[i] = static_cast<int16_t>(rng.Int(-32768, 32767));
  int32_t q4_s[4], q4_v[4];
  simd::force_scalar = true;
  simd::DotI16I16x4(acc_s.data(), b16_4.data(), b16_4.data() + n,
                    b16_4.data() + 2 * n, b16_4.data() + 3 * n, n, q4_s);
  simd::force_scalar = false;
  simd::DotI16I16x4(acc_s.data(), b16_4.data(), b16_4.data() + n,
                    b16_4.data() + 2 * n, b16_4.data() + 3 * n, n, q4_v);
  Check(std::memcmp(q4_s, q4_v, sizeof(q4_s)) == 0, "DotI16I16x4", n, seed);

  // Packed policy hidden readout (0..4096 activations, exact SDOT/SMMLA parity)
  nnue::AlignedBuffer<int16_t> hl(n);
  nnue::AlignedBuffer<int8_t> hl_packed(static_cast<size_t>(2) * n);
  for (int i = 0; i < n; ++i) hl[i] = static_cast<int16_t>(rng.Int(0, 4096));
  simd::force_scalar = false;
  simd::PackPolicyHidden(hl.data(), n, hl_packed.data());
  simd::force_scalar = true;
  const int32_t p1_s = simd::DotPolicyHiddenx1(hl.data(), hl_packed.data(), base.data(), n);
  simd::DotPolicyHiddenx4(hl.data(), hl_packed.data(), base.data(),
                          base.data() + n, base.data() + 2 * n,
                          base.data() + 3 * n, n, q4_s);
  simd::force_scalar = false;
  const int32_t p1_v = simd::DotPolicyHiddenx1(hl.data(), hl_packed.data(), base.data(), n);
  simd::DotPolicyHiddenx4(hl.data(), hl_packed.data(), base.data(),
                          base.data() + n, base.data() + 2 * n,
                          base.data() + 3 * n, n, q4_v);
  Check(p1_s == p1_v, "DotPolicyHiddenx1", n, seed);
  Check(std::memcmp(q4_s, q4_v, sizeof(q4_s)) == 0, "DotPolicyHiddenx4", n, seed);
}

void RunGemmCase(int B, int N, int K, int seed) {
  using namespace jhbr5;
  Rng rng{static_cast<uint64_t>(seed) * 1000033ULL + B * 97 + N * 13 + K};
  nnue::AlignedBuffer<int8_t> A(static_cast<size_t>(B) * K);
  nnue::AlignedBuffer<int8_t> W(static_cast<size_t>(N) * K);
  nnue::AlignedBuffer<int8_t> W_packed(simd::GemmPackedBytes(N, K));
  nnue::AlignedBuffer<int32_t> C_s(static_cast<size_t>(B) * N);
  nnue::AlignedBuffer<int32_t> C_v(static_cast<size_t>(B) * N);
  // Activations in [0, 127] (portable int8/uint8 contract), weights [-128, 127].
  for (size_t i = 0; i < A.size(); ++i) A[i] = static_cast<int8_t>(rng.Int(0, 127));
  for (size_t i = 0; i < W.size(); ++i) W[i] = static_cast<int8_t>(rng.Int(-128, 127));

  simd::force_scalar = false;
  simd::PackGemmWeights(W.data(), N, K, W_packed.data());
  simd::GemmI8I8(A.data(), W.data(), W_packed.data(), C_v.data(), B, N, K);

  simd::force_scalar = true;
  simd::GemmI8I8(A.data(), W.data(), W_packed.data(), C_s.data(), B, N, K);
  simd::force_scalar = false;

  if (std::memcmp(C_s.data(), C_v.data(), static_cast<size_t>(B) * N * sizeof(int32_t)) != 0) {
    std::printf("FAIL GemmI8I8 B=%d N=%d K=%d seed=%d\n", B, N, K, seed);
    ++failures;
  }

  // Also test K-major NNZ-sparse B=1 matvec with ~60% zero chunks (realistic SCReLU).
  if (B == 1) {
    const size_t sb = simd::SparseMatVecBytes(N, K);
    nnue::AlignedBuffer<int8_t> W_sparse(sb);
    if (sb) simd::PackSparseMatVecWeights(W.data(), N, K, W_sparse.data());
    for (size_t i = 0; i < A.size(); ++i) {
      if ((rng.Next() & 7) != 0) A[i] = 0;  // ~12.5% non-zero bytes
    }
    simd::force_scalar = false;
    simd::GemmI8I8(A.data(), W.data(), W_packed.data(), C_v.data(), 1, N, K,
                   sb ? W_sparse.data() : nullptr);
    simd::force_scalar = true;
    simd::GemmI8I8(A.data(), W.data(), W_packed.data(), C_s.data(), 1, N, K);
    simd::force_scalar = false;
    if (std::memcmp(C_s.data(), C_v.data(), static_cast<size_t>(N) * sizeof(int32_t)) != 0) {
      std::printf("FAIL GemmI8I8(sparse) N=%d K=%d seed=%d\n", N, K, seed);
      ++failures;
    }
  }
}

}  // namespace

int main() {
  for (int n : {256, 512, 1024, 2048}) {
    for (int seed = 0; seed < 8; ++seed) RunCase(n, seed);
  }
  for (int B : {1, 4, 15, 16, 24, 32}) {
    for (int N : {16, 32, 64, 96, 256}) {
      for (int K : {16, 64, 256}) {
        RunGemmCase(B, N, K, B + N + K);
      }
    }
  }
  RunGemmCase(16, 256, 2048, 77);
  std::printf("test_nnue_kernels backend=%s: %s\n", jhbr5::simd::BackendName(),
              failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
