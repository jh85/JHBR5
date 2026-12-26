#include "nnue/random_net.h"

#include <cstdio>
#include <cstring>
#include <vector>

#include "nnue/net_format.h"
#include "nnue/types.h"

namespace jhbr5::nnue {

namespace {

struct SplitMix64 {
  uint64_t s;
  uint64_t Next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  int Int(int lo, int hi) {  // inclusive
    return lo + static_cast<int>(Next() % static_cast<uint64_t>(hi - lo + 1));
  }
  float Uniform(float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(Next() >> 40) / static_cast<float>(1u << 24);
  }
};

template <typename T>
void Fill(std::vector<T>& v, SplitMix64& rng, int lo, int hi) {
  for (auto& x : v) x = static_cast<T>(rng.Int(lo, hi));
}

void FillF(std::vector<float>& v, SplitMix64& rng, float lo, float hi) {
  for (auto& x : v) x = rng.Uniform(lo, hi);
}

NetHeader BaseHeader(uint32_t kind) {
  NetHeader h{};
  h.kind = kind;
  h.feature_set_id = FeatureSetId();
  h.qa = kQA;
  h.q_pst = kQPst;
  return h;
}

}  // namespace

bool WriteRandomValueNet(const std::string& path, int l1, uint64_t seed,
                         std::string* err, int l2, int l3, bool l2_skip) {
  SplitMix64 rng{seed};
  const size_t L1 = static_cast<size_t>(l1);
  const size_t L2 = static_cast<size_t>(l2);
  const size_t L3 = static_cast<size_t>(l3);
  const size_t half3 = 3 * L1 / 2;
  const size_t S = static_cast<size_t>(kValueStacks);
  std::vector<int8_t> a_w(static_cast<size_t>(kGroupAInputs) * L1);
  std::vector<int16_t> a_b(L1);
  std::vector<int8_t> b_w(static_cast<size_t>(kGroupBInputs) * L1);
  std::vector<int16_t> b_b(L1);
  std::vector<int16_t> l2_w(S * L2 * half3);
  std::vector<int16_t> l2_b(S * L2);
  std::vector<float> l3_w(S * L3 * L2), l3_b(S * L3);
  std::vector<float> l4_w(S * static_cast<size_t>(3) * L3), l4_b(S * 3);
  std::vector<float> l2_skip_w;
  std::vector<int16_t> pst(static_cast<size_t>(kNumSlots) * 3);
  Fill(a_w, rng, -6, 6);
  Fill(a_b, rng, 0, 64);
  Fill(b_w, rng, -6, 6);
  Fill(b_b, rng, 0, 64);
  Fill(l2_w, rng, -200, 200);
  Fill(l2_b, rng, -100, 100);
  FillF(l3_w, rng, -0.3f, 0.3f);
  FillF(l3_b, rng, -0.3f, 0.3f);
  FillF(l4_w, rng, -0.3f, 0.3f);
  FillF(l4_b, rng, -0.3f, 0.3f);
  if (l2_skip) {
    l2_skip_w.resize(S * 3 * L2);
    FillF(l2_skip_w, rng, -0.1f, 0.1f);
  }
  Fill(pst, rng, -8, 8);

  NetWriter w;
  w.AddTensor("a_w", DType::kI8, {kGroupAInputs, L1}, a_w.data());
  w.AddTensor("a_b", DType::kI16, {L1}, a_b.data());
  w.AddTensor("b_w", DType::kI8, {kGroupBInputs, L1}, b_w.data());
  w.AddTensor("b_b", DType::kI16, {L1}, b_b.data());
  w.AddTensor("l2_w", DType::kI16, {S, L2, half3}, l2_w.data());
  w.AddTensor("l2_b", DType::kI16, {S, L2}, l2_b.data());
  w.AddTensor("l3_w", DType::kF32, {S, L3, L2}, l3_w.data());
  w.AddTensor("l3_b", DType::kF32, {S, L3}, l3_b.data());
  w.AddTensor("l4_w", DType::kF32, {S, 3, L3}, l4_w.data());
  w.AddTensor("l4_b", DType::kF32, {S, 3}, l4_b.data());
  if (l2_skip) {
    w.AddTensor("l2_skip_w", DType::kF32, {S, 3, L2}, l2_skip_w.data());
  }
  w.AddTensor("pst", DType::kI16, {kNumSlots, 3}, pst.data());

  NetHeader h = BaseHeader(kNetKindValue);
  h.l1[0] = h.l1[1] = h.l1[2] = static_cast<uint32_t>(l1);
  h.l1[3] = static_cast<uint32_t>(kValueStacks);
  h.l2 = static_cast<uint32_t>(l2);
  h.l3 = static_cast<uint32_t>(l3);
  h.qb = 256;
  return w.Write(path, h, err);
}

bool WriteRandomPolicyNet(const std::string& path, int l1, bool see_doubling,
                          uint64_t seed, std::string* err) {
  SplitMix64 rng{seed ^ 0x5eedULL};
  const size_t L1 = static_cast<size_t>(l1);
  const size_t rows = see_doubling ? kNumBucketsSee : kNumBuckets;
  std::vector<int8_t> l1_w(static_cast<size_t>(kPolicyInputs) * L1);
  std::vector<int16_t> l1_b(L1);
  std::vector<int8_t> out_w(rows * (L1 / 2));
  std::vector<int16_t> out_b(rows);
  Fill(l1_w, rng, -6, 6);
  Fill(l1_b, rng, 0, 64);
  Fill(out_w, rng, -10, 10);
  Fill(out_b, rng, -100, 100);

  NetWriter w;
  w.AddTensor("l1_w", DType::kI8, {kPolicyInputs, L1}, l1_w.data());
  w.AddTensor("l1_b", DType::kI16, {L1}, l1_b.data());
  w.AddTensor("out_w", DType::kI8, {rows, L1 / 2}, out_w.data());
  w.AddTensor("out_b", DType::kI16, {rows}, out_b.data());

  NetHeader h = BaseHeader(kNetKindPolicy);
  h.bucket_table_id = BucketTableId(see_doubling);
  h.l1[0] = static_cast<uint32_t>(l1);
  h.qb = kPolicyQB;
  return w.Write(path, h, err);
}

bool WriteRandomValueNetFS6(const std::string& path, int l1, int l2,
                            int num_res, uint64_t seed, std::string* err,
                            bool l2_skip, bool mlh) {
  SplitMix64 rng{seed ^ 0xf56ULL};
  const size_t L1 = static_cast<size_t>(l1);
  const size_t L2 = static_cast<size_t>(l2);
  const size_t half3 = 3 * L1 / 2;
  const size_t S = static_cast<size_t>(kValueStacks);
  std::vector<int8_t> a_w(static_cast<size_t>(kGroupAInputs) * L1);
  std::vector<int16_t> a_b(L1);
  std::vector<int8_t> b_w(static_cast<size_t>(kGroupBInputs) * L1);
  std::vector<int16_t> b_b(L1);
  std::vector<int8_t> l2_w(S * L2 * half3);
  std::vector<int32_t> l2_b(S * L2);
  std::vector<std::vector<int8_t>> rw1(num_res), rw2(num_res);
  std::vector<std::vector<int32_t>> rb1(num_res), rb2(num_res);
  std::vector<float> l4_w(S * 3 * L2), l4_b(S * 3);
  std::vector<float> l2_skip_w;
  std::vector<float> mlh_w, mlh_b;
  std::vector<int16_t> pst(static_cast<size_t>(kNumSlots) * 3);

  Fill(a_w, rng, -6, 6);
  Fill(a_b, rng, 0, 64);
  Fill(b_w, rng, -6, 6);
  Fill(b_b, rng, 0, 64);
  Fill(l2_w, rng, -12, 12);
  Fill(l2_b, rng, -2048, 2048);
  for (int r = 0; r < num_res; ++r) {
    rw1[r].resize(S * L2 * L2);
    rb1[r].resize(S * L2);
    rw2[r].resize(S * L2 * L2);
    rb2[r].resize(S * L2);
    Fill(rw1[r], rng, -12, 12);
    Fill(rb1[r], rng, -1024, 1024);
    Fill(rw2[r], rng, -8, 8);
    Fill(rb2[r], rng, -1024, 1024);
  }
  FillF(l4_w, rng, -0.25f, 0.25f);
  FillF(l4_b, rng, -0.25f, 0.25f);
  if (l2_skip) {
    l2_skip_w.resize(S * 3 * L2);
    FillF(l2_skip_w, rng, -0.1f, 0.1f);
  }
  if (mlh) {
    mlh_w.resize(S * L2);
    mlh_b.resize(S);
    FillF(mlh_w, rng, -0.1f, 0.1f);
    FillF(mlh_b, rng, 0.3f, 0.8f);
  }
  Fill(pst, rng, -8, 8);

  NetWriter w;
  w.AddTensor("a_w", DType::kI8, {kGroupAInputs, L1}, a_w.data());
  w.AddTensor("a_b", DType::kI16, {L1}, a_b.data());
  w.AddTensor("b_w", DType::kI8, {kGroupBInputs, L1}, b_w.data());
  w.AddTensor("b_b", DType::kI16, {L1}, b_b.data());
  w.AddTensor("l2_w", DType::kI8, {S, L2, half3}, l2_w.data());
  w.AddTensor("l2_b", DType::kI32, {S, L2}, l2_b.data());
  char name[16];
  for (int r = 0; r < num_res; ++r) {
    std::snprintf(name, sizeof(name), "r%d_w1", r);
    w.AddTensor(name, DType::kI8, {S, L2, L2}, rw1[r].data());
    std::snprintf(name, sizeof(name), "r%d_b1", r);
    w.AddTensor(name, DType::kI32, {S, L2}, rb1[r].data());
    std::snprintf(name, sizeof(name), "r%d_w2", r);
    w.AddTensor(name, DType::kI8, {S, L2, L2}, rw2[r].data());
    std::snprintf(name, sizeof(name), "r%d_b2", r);
    w.AddTensor(name, DType::kI32, {S, L2}, rb2[r].data());
  }
  w.AddTensor("l4_w", DType::kF32, {S, 3, L2}, l4_w.data());
  w.AddTensor("l4_b", DType::kF32, {S, 3}, l4_b.data());
  if (l2_skip) w.AddTensor("l2_skip_w", DType::kF32, {S, 3, L2}, l2_skip_w.data());
  if (mlh) {
    w.AddTensor("mlh_w", DType::kF32, {S, 1, L2}, mlh_w.data());
    w.AddTensor("mlh_b", DType::kF32, {S, 1}, mlh_b.data());
  }
  w.AddTensor("pst", DType::kI16, {kNumSlots, 3}, pst.data());

  NetHeader h = BaseHeader(kNetKindValue);
  h.l1[0] = h.l1[1] = h.l1[2] = static_cast<uint32_t>(l1);
  h.l1[3] = static_cast<uint32_t>(kValueStacks);
  h.l2 = static_cast<uint32_t>(l2);
  h.l3 = static_cast<uint32_t>(num_res);
  h.qb = kDenseQW;
  return w.Write(path, h, err);
}

bool WriteRandomValueNetFS7(const std::string& path, int l1, int sparse_dim,
                            int sp_channels, int sp_blocks, int fuse_h,
                            uint64_t seed, std::string* err,
                            bool l2_skip, bool mlh) {
  SplitMix64 rng{seed ^ 0xf57ULL};
  const size_t L1 = static_cast<size_t>(l1);
  const size_t L2 = static_cast<size_t>(sparse_dim);
  const size_t C = static_cast<size_t>(sp_channels);
  const size_t FH = static_cast<size_t>(fuse_h);
  const size_t half3 = 3 * L1 / 2;
  const size_t fuse_in = L2 + 4 * C;
  const size_t S = static_cast<size_t>(kValueStacks);

  std::vector<int8_t> a_w(static_cast<size_t>(kGroupAInputs) * L1);
  std::vector<int16_t> a_b(L1);
  std::vector<int8_t> b_w(static_cast<size_t>(kGroupBInputs) * L1);
  std::vector<int16_t> b_b(L1);
  std::vector<int8_t> l2_w(S * L2 * half3);
  std::vector<int32_t> l2_b(S * L2);
  std::vector<int16_t> sp_sq_emb(static_cast<size_t>(kSpatialSqTokens) * C);
  std::vector<int16_t> sp_pos_emb(static_cast<size_t>(kSpatialTokens) * C);
  std::vector<int16_t> sp_hand_emb(static_cast<size_t>(kHandSlots) * C);
  std::vector<int16_t> sp_ctx_emb(static_cast<size_t>(kSpatialCtxInputs) * C);
  std::vector<std::vector<int8_t>> tok_w(sp_blocks), dw_w(sp_blocks), ch1_w(sp_blocks), ch2_w(sp_blocks);
  std::vector<std::vector<int32_t>> tok_b(sp_blocks), dw_b(sp_blocks), ch1_b(sp_blocks), ch2_b(sp_blocks);
  std::vector<int8_t> fuse_w(S * FH * fuse_in);
  std::vector<int32_t> fuse_b(S * FH);
  std::vector<float> l4_w(S * 3 * FH), l4_b(S * 3);
  std::vector<float> l2_skip_w;
  std::vector<float> mlh_w, mlh_b;
  std::vector<int16_t> pst(static_cast<size_t>(kNumSlots) * 3);

  Fill(a_w, rng, -6, 6);
  Fill(a_b, rng, 0, 64);
  Fill(b_w, rng, -6, 6);
  Fill(b_b, rng, 0, 64);
  Fill(l2_w, rng, -12, 12);
  Fill(l2_b, rng, -2048, 2048);
  Fill(sp_sq_emb, rng, -256, 512);
  Fill(sp_pos_emb, rng, -128, 128);
  Fill(sp_hand_emb, rng, -64, 64);
  Fill(sp_ctx_emb, rng, -32, 32);
  for (int b = 0; b < sp_blocks; ++b) {
    tok_w[b].resize(static_cast<size_t>(kSpatialTokens) * kSpatialTokens);
    tok_b[b].resize(kSpatialTokens);
    dw_w[b].resize(C * 9);
    dw_b[b].resize(C);
    ch1_w[b].resize(2 * C * C);
    ch1_b[b].resize(2 * C);
    ch2_w[b].resize(C * 2 * C);
    ch2_b[b].resize(C);
    Fill(tok_w[b], rng, -8, 8);
    Fill(tok_b[b], rng, -512, 512);
    Fill(dw_w[b], rng, -16, 16);
    Fill(dw_b[b], rng, -512, 512);
    Fill(ch1_w[b], rng, -16, 16);
    Fill(ch1_b[b], rng, -1024, 1024);
    Fill(ch2_w[b], rng, -12, 12);
    Fill(ch2_b[b], rng, -512, 512);
  }
  Fill(fuse_w, rng, -12, 12);
  Fill(fuse_b, rng, -2048, 2048);
  FillF(l4_w, rng, -0.25f, 0.25f);
  FillF(l4_b, rng, -0.25f, 0.25f);
  if (l2_skip) {
    l2_skip_w.resize(S * 3 * L2);
    FillF(l2_skip_w, rng, -0.1f, 0.1f);
  }
  if (mlh) {
    mlh_w.resize(S * FH);
    mlh_b.resize(S);
    FillF(mlh_w, rng, -0.1f, 0.1f);
    FillF(mlh_b, rng, 0.3f, 0.8f);
  }
  Fill(pst, rng, -8, 8);

  NetWriter w;
  w.AddTensor("a_w", DType::kI8, {kGroupAInputs, L1}, a_w.data());
  w.AddTensor("a_b", DType::kI16, {L1}, a_b.data());
  w.AddTensor("b_w", DType::kI8, {kGroupBInputs, L1}, b_w.data());
  w.AddTensor("b_b", DType::kI16, {L1}, b_b.data());
  w.AddTensor("l2_w", DType::kI8, {S, L2, half3}, l2_w.data());
  w.AddTensor("l2_b", DType::kI32, {S, L2}, l2_b.data());
  w.AddTensor("sp_sq_emb", DType::kI16, {kSpatialSqTokens, C}, sp_sq_emb.data());
  w.AddTensor("sp_pos_emb", DType::kI16, {kSpatialTokens, C}, sp_pos_emb.data());
  w.AddTensor("sp_hand_emb", DType::kI16, {kHandSlots, C}, sp_hand_emb.data());
  w.AddTensor("sp_ctx_emb", DType::kI16, {kSpatialCtxInputs, C}, sp_ctx_emb.data());
  char name[16];
  for (int b = 0; b < sp_blocks; ++b) {
    std::snprintf(name, sizeof(name), "s%d_tok_w", b);
    w.AddTensor(name, DType::kI8, {kSpatialTokens, kSpatialTokens}, tok_w[b].data());
    std::snprintf(name, sizeof(name), "s%d_tok_b", b);
    w.AddTensor(name, DType::kI32, {kSpatialTokens}, tok_b[b].data());
    std::snprintf(name, sizeof(name), "s%d_dw_w", b);
    w.AddTensor(name, DType::kI8, {C, 9}, dw_w[b].data());
    std::snprintf(name, sizeof(name), "s%d_dw_b", b);
    w.AddTensor(name, DType::kI32, {C}, dw_b[b].data());
    std::snprintf(name, sizeof(name), "s%d_ch1_w", b);
    w.AddTensor(name, DType::kI8, {2 * C, C}, ch1_w[b].data());
    std::snprintf(name, sizeof(name), "s%d_ch1_b", b);
    w.AddTensor(name, DType::kI32, {2 * C}, ch1_b[b].data());
    std::snprintf(name, sizeof(name), "s%d_ch2_w", b);
    w.AddTensor(name, DType::kI8, {C, 2 * C}, ch2_w[b].data());
    std::snprintf(name, sizeof(name), "s%d_ch2_b", b);
    w.AddTensor(name, DType::kI32, {C}, ch2_b[b].data());
  }
  w.AddTensor("fuse_w", DType::kI8, {S, FH, fuse_in}, fuse_w.data());
  w.AddTensor("fuse_b", DType::kI32, {S, FH}, fuse_b.data());
  w.AddTensor("l4_w", DType::kF32, {S, 3, FH}, l4_w.data());
  w.AddTensor("l4_b", DType::kF32, {S, 3}, l4_b.data());
  if (l2_skip) w.AddTensor("l2_skip_w", DType::kF32, {S, 3, L2}, l2_skip_w.data());
  if (mlh) {
    w.AddTensor("mlh_w", DType::kF32, {S, 1, FH}, mlh_w.data());
    w.AddTensor("mlh_b", DType::kF32, {S, 1}, mlh_b.data());
  }
  w.AddTensor("pst", DType::kI16, {kNumSlots, 3}, pst.data());

  NetHeader h = BaseHeader(kNetKindValue);
  h.l1[0] = h.l1[1] = h.l1[2] = static_cast<uint32_t>(l1);
  h.l1[3] = static_cast<uint32_t>(kValueStacks);
  h.l2 = static_cast<uint32_t>(sparse_dim);
  h.l3 = static_cast<uint32_t>(fuse_h);
  h.qb = kDenseQW;
  return w.Write(path, h, err);
}

bool WriteRandomPolicyNetMB4(const std::string& path, int l1, int h1, int h2,
                             bool see_doubling, bool use_move_feats,
                             uint64_t seed, std::string* err) {
  SplitMix64 rng{seed ^ 0x4b4ULL};
  const size_t L1 = static_cast<size_t>(l1);
  const size_t H1 = static_cast<size_t>(h1);
  const size_t H2 = static_cast<size_t>(h2);
  const size_t rows = see_doubling ? kNumBucketsSee : kNumBuckets;
  std::vector<int8_t> l1_w(static_cast<size_t>(kPolicyInputs) * L1);
  std::vector<int16_t> l1_b(L1);
  std::vector<int8_t> h1_w(H1 * (L1 / 2));
  std::vector<int32_t> h1_b(H1);
  std::vector<int8_t> h2_w(H2 * H1);
  std::vector<int32_t> h2_b(H2);
  std::vector<int8_t> out_w(rows * H2);
  std::vector<int32_t> out_b(rows);
  std::vector<int8_t> mv_w;
  std::vector<int32_t> mv_b;

  Fill(l1_w, rng, -6, 6);
  Fill(l1_b, rng, 0, 64);
  Fill(h1_w, rng, -12, 12);
  Fill(h1_b, rng, -2048, 2048);
  Fill(h2_w, rng, -12, 12);
  Fill(h2_b, rng, -2048, 2048);
  Fill(out_w, rng, -12, 12);
  Fill(out_b, rng, -4096, 4096);
  if (use_move_feats) {
    mv_w.resize(static_cast<size_t>(kPolicyMoveFeats) * H2);
    mv_b.resize(kPolicyMoveFeats);
    Fill(mv_w, rng, -16, 16);
    Fill(mv_b, rng, -2048, 2048);
  }

  NetWriter w;
  w.AddTensor("l1_w", DType::kI8, {kPolicyInputs, L1}, l1_w.data());
  w.AddTensor("l1_b", DType::kI16, {L1}, l1_b.data());
  w.AddTensor("h1_w", DType::kI8, {H1, L1 / 2}, h1_w.data());
  w.AddTensor("h1_b", DType::kI32, {H1}, h1_b.data());
  w.AddTensor("h2_w", DType::kI8, {H2, H1}, h2_w.data());
  w.AddTensor("h2_b", DType::kI32, {H2}, h2_b.data());
  w.AddTensor("out_w", DType::kI8, {rows, H2}, out_w.data());
  w.AddTensor("out_b", DType::kI32, {rows}, out_b.data());
  if (use_move_feats) {
    w.AddTensor("mv_w", DType::kI8, {kPolicyMoveFeats, H2}, mv_w.data());
    w.AddTensor("mv_b", DType::kI32, {kPolicyMoveFeats}, mv_b.data());
  }

  NetHeader h = BaseHeader(kNetKindPolicy);
  h.bucket_table_id = BucketTableId(see_doubling);
  h.l1[0] = static_cast<uint32_t>(l1);
  h.l2 = static_cast<uint32_t>(h1);
  h.l3 = static_cast<uint32_t>(h2);
  h.qb = kDenseQW;
  return w.Write(path, h, err);
}

}  // namespace jhbr5::nnue
