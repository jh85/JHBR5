#include "nnue/value_net.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "nnue/simd.h"

namespace jhbr5::nnue {

bool ValueNet::Load(const std::string& path, std::string* err) {
  if (!file_.Load(path, err)) return false;
  const NetHeader& h = file_.header();
  if (h.kind != kNetKindValue) {
    *err = path + ": not a value network";
    return false;
  }
  if (h.feature_set_id == FeatureSetId() ||
      h.feature_set_id == ValueFeatureSetId()) {
    ek_mode_ = EkMode::kFs5;
  } else if (h.feature_set_id == ValueFeatureSetIdFS4G()) {
    ek_mode_ = EkMode::kFs4Gated;
  } else if (h.feature_set_id == ValueFeatureSetIdFS4()) {
    ek_mode_ = EkMode::kFs4All;
  } else if (h.feature_set_id == ValueFeatureSetIdFS3() ||
             h.feature_set_id == PolicyFeatureSetId()) {
    ek_mode_ = EkMode::kNone;
  } else {
    *err = path + ": feature set id mismatch (net was trained for a different mapping)";
    return false;
  }
  l1_ = static_cast<int>(h.l1[0]);
  l2_ = static_cast<int>(h.l2);
  l3_ = static_cast<int>(h.l3);
  qb_ = static_cast<int>(h.qb);
  if (l1_ <= 0 || l1_ % 256 != 0 || h.l1[1] != h.l1[0] || h.l1[2] != h.l1[0] ||
      l2_ <= 0 || l2_ > kMaxValueL2 || l3_ <= 0 || l3_ > kMaxValueL3 ||
      h.qa != kQA || h.q_pst != kQPst || qb_ <= 0) {
    *err = path + ": unsupported value-net dimensions";
    return false;
  }
  const auto L1 = static_cast<uint64_t>(l1_);
  const auto L2 = static_cast<uint64_t>(l2_);
  const auto L3 = static_cast<uint64_t>(l3_);
  const uint64_t half3 = 3 * L1 / 2;
  const uint64_t S = static_cast<uint64_t>(kValueStacks);
  const uint64_t b_rows = static_cast<uint64_t>(
      ek_mode_ == EkMode::kFs5
          ? kGroupBInputs
          : (ek_mode_ != EkMode::kNone ? kGroupBInputsFS4 : kGroupBInputsFS3));
  a_w = file_.TensorAs<int8_t>("a_w", DType::kI8, {kGroupAInputs, L1}, err);
  a_b = file_.TensorAs<int16_t>("a_b", DType::kI16, {L1}, err);
  b_w = file_.TensorAs<int8_t>("b_w", DType::kI8, {b_rows, L1}, err);
  b_b = file_.TensorAs<int16_t>("b_b", DType::kI16, {L1}, err);
  l2_w = file_.TensorAs<int16_t>("l2_w", DType::kI16, {S, L2, half3}, err);
  l2_b = file_.TensorAs<int16_t>("l2_b", DType::kI16, {S, L2}, err);
  l3_w = file_.TensorAs<float>("l3_w", DType::kF32, {S, L3, L2}, err);
  l3_b = file_.TensorAs<float>("l3_b", DType::kF32, {S, L3}, err);
  l4_w = file_.TensorAs<float>("l4_w", DType::kF32, {S, 3, L3}, err);
  l4_b = file_.TensorAs<float>("l4_b", DType::kF32, {S, 3}, err);
  pst = file_.TensorAs<int16_t>("pst", DType::kI16, {kNumSlots, 3}, err);
  has_l2_skip_ = false;
  l2_skip_w = nullptr;
  if (file_.HasTensor("l2_skip_w")) {
    l2_skip_w = file_.TensorAs<float>("l2_skip_w", DType::kF32, {S, 3, L2}, err);
    if (!l2_skip_w) return false;
    has_l2_skip_ = true;
  }
  has_mlh_ = false;
  mlh_w = nullptr;
  mlh_b = nullptr;
  if (file_.HasTensor("mlh_w")) {
    mlh_w = file_.TensorAs<float>("mlh_w", DType::kF32, {S, 1, L3}, err);
    mlh_b = file_.TensorAs<float>("mlh_b", DType::kF32, {S, 1}, err);
    if (!mlh_w || !mlh_b) return false;
    has_mlh_ = true;
  }
  return a_w && a_b && b_w && b_b && l2_w && l2_b && l3_w && l3_b && l4_w &&
         l4_b && pst;
}

ValueScratch::ValueScratch(const ValueNet& net)
    : net_(&net),
      l1_(net.l1()),
      cache_acc_(static_cast<size_t>(2) * kKingBuckets * net.l1()),
      acc_b_(net.l1()),
      act_(static_cast<size_t>(3) * net.l1() / 2) {
  Reset();
}

void ValueScratch::Reset() {
  for (auto& frame : state_) {
    for (auto& st : frame) st = FrameState{};
  }
  rows_a_ = rows_b_ = evals_ = 0;
}

const int16_t* ValueScratch::RefreshFrame(const ShogiBoard& board, Color p) {
  bool mirror = false;
  const int k = KingBucket(board, p, &mirror);
  int16_t* acc = cache_acc_.data() + (static_cast<size_t>(p) * kKingBuckets + k) * l1_;
  FrameState* st = &state_[p][k];
  if (!st->initialized || st->mirrored != mirror) {
    simd::CopyBias(acc, net_->a_b, l1_);
    std::memset(st->pieces, 0, sizeof(st->pieces));
    std::memset(st->hand, 0, sizeof(st->hand));
    st->mirrored = mirror;
  }
  GroupADiff(board, p, st, &adds_, &subs_, HasHalfKA(net_->ek_mode()));
  const size_t stride = static_cast<size_t>(l1_);
  for (int i = 0; i < adds_.n; ++i) simd::Prefetch(net_->a_w + adds_.idx[i] * stride);
  for (int i = 0; i < subs_.n; ++i) simd::Prefetch(net_->a_w + subs_.idx[i] * stride);
  simd::UpdateRows(acc, l1_, net_->a_w, stride, adds_.idx, adds_.n, subs_.idx,
                   subs_.n);
  rows_a_ += static_cast<uint64_t>(adds_.n + subs_.n);
  return acc;
}

namespace {

inline float SCReLU(float x) {
  x = std::clamp(x, 0.0f, 1.0f);
  return x * x;
}

}  // namespace

Wdl ValueScratch::Evaluate(const ShogiBoard& board) {
  ++evals_;
  const Color stm = board.side_to_move();
  const int16_t* acc_us = RefreshFrame(board, stm);
  const int16_t* acc_them = RefreshFrame(board, ~stm);

  const int n_slots = GroupBFeatures(board, &feats_b_, net_->ek_mode());
  const size_t stride = static_cast<size_t>(l1_);
  for (int i = 0; i < feats_b_.n; ++i) simd::Prefetch(net_->b_w + feats_b_.idx[i] * stride);
  const int half = l1_ / 2;
  int16_t* act = act_.data();
  simd::PairwiseMul(acc_us, l1_, kQA, 0, act);
  simd::PairwiseMul(acc_them, l1_, kQA, 0, act + half);
  simd::AccumulatePairwise(net_->b_b, l1_, net_->b_w, stride, feats_b_.idx,
                           feats_b_.n, kQA, 0, act + 2 * half);
  rows_b_ += static_cast<uint64_t>(feats_b_.n);

  const int stack = ValueBucket(board);
  const int n2 = 3 * half;
  const int l2 = net_->l2();
  const int l3 = net_->l3();
  const int16_t* l2_w = net_->l2_w + static_cast<size_t>(stack) * l2 * n2;
  const int16_t* l2_b = net_->l2_b + static_cast<size_t>(stack) * l2;
  const float* l3_w = net_->l3_w + static_cast<size_t>(stack) * l3 * l2;
  const float* l3_b = net_->l3_b + static_cast<size_t>(stack) * l3;
  const float* l4_w = net_->l4_w + static_cast<size_t>(stack) * 3 * l3;
  const float* l4_b = net_->l4_b + static_cast<size_t>(stack) * 3;

  const float inv_qa2 = 1.0f / static_cast<float>(kQA * kQA);
  const float inv_qb = 1.0f / static_cast<float>(net_->qb());
  float sx[kMaxValueL2];
  int j = 0;
  for (; j + 4 <= l2; j += 4) {
    int32_t s[4];
    simd::DotI16I16x4(act,
                      l2_w + static_cast<size_t>(j) * n2,
                      l2_w + static_cast<size_t>(j + 1) * n2,
                      l2_w + static_cast<size_t>(j + 2) * n2,
                      l2_w + static_cast<size_t>(j + 3) * n2,
                      n2, s);
    for (int k = 0; k < 4; ++k) {
      const float x =
          (static_cast<float>(s[k]) * inv_qa2 + static_cast<float>(l2_b[j + k])) *
          inv_qb;
      sx[j + k] = SCReLU(x);
    }
  }
  for (; j < l2; ++j) {
    const int32_t s = simd::DotI16I16(l2_w + static_cast<size_t>(j) * n2, act, n2);
    const float x = (static_cast<float>(s) * inv_qa2 + static_cast<float>(l2_b[j])) * inv_qb;
    sx[j] = SCReLU(x);
  }

  float sy[kMaxValueL3];
  for (int j = 0; j < l3; ++j) {
    float s = l3_b[j];
    const float* w = l3_w + static_cast<size_t>(j) * l2;
    for (int i = 0; i < l2; ++i) s += w[i] * sx[i];
    sy[j] = SCReLU(s);
  }

  float z[3];
  for (int k = 0; k < 3; ++k) {
    float s = l4_b[k];
    const float* w = l4_w + static_cast<size_t>(k) * l3;
    for (int j = 0; j < l3; ++j) s += w[j] * sy[j];
    z[k] = s;
  }
  if (net_->has_l2_skip()) {
    const float* sw = net_->l2_skip_w + static_cast<size_t>(stack) * 3 * l2;
    for (int k = 0; k < 3; ++k) {
      const float* w = sw + static_cast<size_t>(k) * l2;
      float s = 0.0f;
      for (int i = 0; i < l2; ++i) s += w[i] * sx[i];
      z[k] += s;
    }
  }

  // Clamped PST skip covers only absolute board+hand slots [0, kNumSlots).
  int32_t pst_sum[3] = {0, 0, 0};
  for (int i = 0; i < n_slots; ++i) {
    const int16_t* p = net_->pst + static_cast<size_t>(feats_b_.idx[i]) * 3;
    pst_sum[0] += p[0];
    pst_sum[1] += p[1];
    pst_sum[2] += p[2];
  }
  const float inv_qpst = 1.0f / static_cast<float>(kQPst);
  for (int k = 0; k < 3; ++k) z[k] += static_cast<float>(pst_sum[k]) * inv_qpst;

  const float m = std::max(z[0], std::max(z[1], z[2]));
  const float e0 = std::exp(z[0] - m);
  const float e1 = std::exp(z[1] - m);
  const float e2 = std::exp(z[2] - m);
  const float inv = 1.0f / (e0 + e1 + e2);
  Wdl out;
  out.win = e0 * inv;
  out.draw = e1 * inv;
  out.loss = e2 * inv;
  if (net_->has_mlh()) {
    const float* mw = net_->mlh_w + static_cast<size_t>(stack) * l3;
    float ms = net_->mlh_b[stack];
    for (int j = 0; j < l3; ++j) ms += mw[j] * sy[j];
    out.moves_left = std::clamp(ms, 0.0f, 3.0f) * 100.0f;
  }
  return out;
}

void ValueScratch::EvaluateBatch(const ShogiBoard* boards, int count,
                                 Wdl* out) {
  for (int i = 0; i < count; ++i) {
    out[i] = Evaluate(boards[i]);
  }
}

}  // namespace jhbr5::nnue
