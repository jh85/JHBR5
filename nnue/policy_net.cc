#include "nnue/policy_net.h"

#include <algorithm>
#include <bit>
#include <cstring>

#include "nnue/simd.h"

namespace jhbr5::nnue {

namespace {

inline float SumTacticalScores(uint32_t mask, const float* feat_scores) {
  float bonus = 0.0f;
  while (mask != 0) {
    const int bit = std::countr_zero(mask);
    bonus += feat_scores[bit];
    mask &= mask - 1;
  }
  return bonus;
}

}  // namespace

bool PolicyNet::Load(const std::string& path, std::string* err) {
  if (!file_.Load(path, err)) return false;
  const NetHeader& h = file_.header();
  if (h.kind != kNetKindPolicy) {
    *err = path + ": not a policy network";
    return false;
  }
  if (h.feature_set_id != FeatureSetId() &&
      h.feature_set_id != ValueFeatureSetIdFS4G() &&
      h.feature_set_id != ValueFeatureSetIdFS4() &&
      h.feature_set_id != PolicyFeatureSetId()) {
    *err = path + ": feature set id mismatch";
    return false;
  }
  if (h.bucket_table_id == BucketTableId(true)) {
    see_ = true;
  } else if (h.bucket_table_id == BucketTableId(false)) {
    see_ = false;
  } else {
    *err = path + ": move bucket table id mismatch";
    return false;
  }
  l1_ = static_cast<int>(h.l1[0]);
  deep_trunk_ = file_.HasTensor("h1_w", DType::kI8);
  has_move_feats_ = false;
  h1_ = 0;
  h2_ = 0;
  h1_w = nullptr;
  h1_b = nullptr;
  h2_w = nullptr;
  h2_b = nullptr;
  out_w = nullptr;
  out_b = nullptr;
  out_b_i32 = nullptr;
  mv_w = nullptr;
  mv_b = nullptr;

  if (l1_ <= 0 || l1_ % 256 != 0 || h.qa != kQA) {
    *err = path + ": unsupported policy-net dimensions";
    return false;
  }
  const auto L1 = static_cast<uint64_t>(l1_);
  const auto rows = static_cast<uint64_t>(num_rows());
  l1_w = file_.TensorAs<int8_t>("l1_w", DType::kI8, {kPolicyInputs, L1}, err);
  l1_b = file_.TensorAs<int16_t>("l1_b", DType::kI16, {L1}, err);
  if (!l1_w || !l1_b) return false;

  if (deep_trunk_) {
    h1_ = static_cast<int>(h.l2);
    h2_ = static_cast<int>(h.l3);
    if (h1_ <= 0 || h1_ > kMaxPolicyH1 || h1_ % 16 != 0 ||
        h2_ <= 0 || h2_ > kMaxPolicyH2 || h2_ % 16 != 0 ||
        h.qb != kDenseQW) {
      *err = path + ": unsupported MB4 policy-net dimensions";
      return false;
    }
    const auto H1 = static_cast<uint64_t>(h1_);
    const auto H2 = static_cast<uint64_t>(h2_);
    h1_w = file_.TensorAs<int8_t>("h1_w", DType::kI8, {H1, L1 / 2}, err);
    h1_b = file_.TensorAs<int32_t>("h1_b", DType::kI32, {H1}, err);
    h2_w = file_.TensorAs<int8_t>("h2_w", DType::kI8, {H2, H1}, err);
    h2_b = file_.TensorAs<int32_t>("h2_b", DType::kI32, {H2}, err);
    out_w = file_.TensorAs<int8_t>("out_w", DType::kI8, {rows, H2}, err);
    out_b_i32 = file_.TensorAs<int32_t>("out_b", DType::kI32, {rows}, err);
    if (!h1_w || !h1_b || !h2_w || !h2_b || !out_w || !out_b_i32) return false;

    if (file_.HasTensor("mv_w")) {
      mv_w = file_.TensorAs<int8_t>("mv_w", DType::kI8, {kPolicyMoveFeats, H2}, err);
      mv_b = file_.TensorAs<int32_t>("mv_b", DType::kI32, {kPolicyMoveFeats}, err);
      if (!mv_w || !mv_b) return false;
      has_move_feats_ = true;
    }

    h1_w_packed_.Allocate(simd::GemmPackedBytes(h1_, l1_ / 2));
    simd::PackGemmWeights(h1_w, h1_, l1_ / 2, h1_w_packed_.data());
    h2_w_packed_.Allocate(simd::GemmPackedBytes(h2_, h1_));
    simd::PackGemmWeights(h2_w, h2_, h1_, h2_w_packed_.data());
    if (const size_t sb1 = simd::SparseMatVecBytes(h1_, l1_ / 2)) {
      h1_w_sparse_.Allocate(sb1);
      simd::PackSparseMatVecWeights(h1_w, h1_, l1_ / 2, h1_w_sparse_.data());
    }
    if (const size_t sb2 = simd::SparseMatVecBytes(h2_, h1_)) {
      h2_w_sparse_.Allocate(sb2);
      simd::PackSparseMatVecWeights(h2_w, h2_, h1_, h2_w_sparse_.data());
    }
    return true;
  }

  if (h.qb != kPolicyQB) {
    *err = path + ": unsupported policy-net dimensions";
    return false;
  }
  out_w = file_.TensorAs<int8_t>("out_w", DType::kI8, {rows, L1 / 2}, err);
  out_b = file_.TensorAs<int16_t>("out_b", DType::kI16, {rows}, err);
  return out_w && out_b;
}

PolicyScratch::PolicyScratch(const PolicyNet& net)
    : net_(&net),
      l1_(net.l1()),
      acc_(net.l1()),
      hl_(net.l1() / 2),
      hl_packed_(net.is_deep_trunk() ? 0 : net.l1()) {
  if (net.is_deep_trunk()) {
    const size_t half = static_cast<size_t>(net.l1() / 2);
    const size_t h1 = static_cast<size_t>(net.h1());
    const size_t h2 = static_cast<size_t>(net.h2());
    const size_t hmax = std::max(h1, h2);
    act_i8_.Allocate(half);
    h1_i8_.Allocate(h1);
    h2_i8_.Allocate(h2);
    acc_i32_.Allocate(hmax);
    batch_act_i8_.Allocate(static_cast<size_t>(kMaxEvalBatch) * half);
    batch_h1_i8_.Allocate(static_cast<size_t>(kMaxEvalBatch) * h1);
    batch_h2_i8_.Allocate(static_cast<size_t>(kMaxEvalBatch) * h2);
    batch_acc_i32_.Allocate(static_cast<size_t>(kMaxEvalBatch) * hmax);
  }
}

void PolicyScratch::ComputeHidden(const ShogiBoard& board) {
  ++expansions_;
  mb_ctx_ = MakeMoveBucketContext(board);
  PolicyFeatures(board, &feats_);
  const size_t stride = static_cast<size_t>(l1_);
  for (int i = 0; i < feats_.n; ++i) simd::Prefetch(net_->l1_w + feats_.idx[i] * stride);
  rows_ += static_cast<uint64_t>(feats_.n);

  if (!net_->is_deep_trunk()) {
    simd::AccumulatePairwise(net_->l1_b, l1_, net_->l1_w, stride, feats_.idx,
                             feats_.n, kQA, kPolicyShift, hl_.data());
    simd::PackPolicyHidden(hl_.data(), l1_ / 2, hl_packed_.data());
    return;
  }

  if (net_->has_move_feats()) {
    tact_ctx_ = MakeMoveTacticalContext(board, mb_ctx_);
  }

  const int half = l1_ / 2;
  simd::AccumulatePairwise(net_->l1_b, l1_, net_->l1_w, stride, feats_.idx,
                           feats_.n, kQA, 7, hl_.data());
  int8_t* act = act_i8_.data();
  for (int i = 0; i < half; ++i) {
    act[i] = static_cast<int8_t>(std::min<int16_t>(hl_[i], 127));
  }

  const int h1 = net_->h1();
  const int h2 = net_->h2();
  simd::GemmI8I8(act, net_->h1_w, net_->h1_w_packed(), acc_i32_.data(), 1, h1, half,
                 net_->h1_w_sparse());
  for (int j = 0; j < h1; ++j) {
    const int32_t c = std::clamp((acc_i32_[j] + net_->h1_b[j] + 32) >> kDenseShift, 0, kQA);
    h1_i8_[j] = static_cast<int8_t>(std::min((c * c) >> 7, 127));
  }

  simd::GemmI8I8(h1_i8_.data(), net_->h2_w, net_->h2_w_packed(), acc_i32_.data(), 1, h2, h1,
                 net_->h2_w_sparse());
  for (int j = 0; j < h2; ++j) {
    const int32_t c = std::clamp((acc_i32_[j] + net_->h2_b[j] + 32) >> kDenseShift, 0, kQA);
    h2_i8_[j] = static_cast<int8_t>(std::min((c * c) >> 7, 127));
  }

  if (net_->has_move_feats()) {
    const float inv_scale = 1.0f / static_cast<float>(kQA * kDenseQW);
    int f = 0;
    for (; f + 4 <= kPolicyMoveFeats; f += 4) {
      int32_t dots[4];
      simd::DotI8I8x4(h2_i8_.data(),
                      net_->mv_w + static_cast<size_t>(f + 0) * h2,
                      net_->mv_w + static_cast<size_t>(f + 1) * h2,
                      net_->mv_w + static_cast<size_t>(f + 2) * h2,
                      net_->mv_w + static_cast<size_t>(f + 3) * h2,
                      h2, dots);
      for (int k = 0; k < 4; ++k) {
        feat_scores_[f + k] =
            static_cast<float>(dots[k] + net_->mv_b[f + k]) * inv_scale;
      }
    }
    for (; f < kPolicyMoveFeats; ++f) {
      const int32_t dot =
          simd::DotI8I8x1(h2_i8_.data(), net_->mv_w + static_cast<size_t>(f) * h2, h2);
      feat_scores_[f] = static_cast<float>(dot + net_->mv_b[f]) * inv_scale;
    }
  }
}

int PolicyScratch::Bucket(const ShogiBoard& board, Move m) const {
  return net_->see_doubling() ? MoveBucketSee(board, mb_ctx_, m)
                              : MoveBucket(board, mb_ctx_, m);
}

float PolicyScratch::Logit(const ShogiBoard& board, Move m) const {
  if (!net_->is_deep_trunk()) {
    const int half = l1_ / 2;
    const int bucket = Bucket(board, m);
    const int8_t* row = net_->out_w + static_cast<size_t>(bucket) * half;
    const int32_t dot =
        simd::DotPolicyHiddenx1(hl_.data(), hl_packed_.data(), row, half);
    const float pre = static_cast<float>(dot) / static_cast<float>(kQA * kPolicyFactor) +
                      static_cast<float>(net_->out_b[bucket]);
    return pre / static_cast<float>(kPolicyQB);
  }
  const int h2 = net_->h2();
  const int bucket = Bucket(board, m);
  const int8_t* row = net_->out_w + static_cast<size_t>(bucket) * h2;
  const int32_t dot = simd::DotI8I8x1(h2_i8_.data(), row, h2);
  float logit = static_cast<float>(dot + net_->out_b_i32[bucket]) /
                static_cast<float>(kQA * kDenseQW);
  if (net_->has_move_feats()) {
    const uint32_t mask = MoveTacticalMask(board, mb_ctx_, tact_ctx_, m);
    logit += SumTacticalScores(mask, feat_scores_);
  }
  return logit;
}

void PolicyScratch::Logits(const ShogiBoard& board, const MoveList& moves,
                           float* logits) {
  ComputeHidden(board);
  const int n = moves.size();
  if (!net_->is_deep_trunk()) {
    const int half = l1_ / 2;
    const float inv_scale = 1.0f / static_cast<float>(kQA * kPolicyFactor);
    const float inv_qb = 1.0f / static_cast<float>(kPolicyQB);
    int buckets[lczero::kMaxLegalMoves];
    for (int i = 0; i < n; ++i) buckets[i] = Bucket(board, moves[i]);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
      if (i + 4 < n) {
        const int p_end = (i + 8 < n) ? (i + 8) : n;
        for (int p = i + 4; p < p_end; ++p) {
          const int8_t* next_row =
              net_->out_w + static_cast<size_t>(buckets[p]) * half;
          for (int off = 0; off < half; off += 128) simd::Prefetch(next_row + off);
        }
      }
      const int b0 = buckets[i];
      const int b1 = buckets[i + 1];
      const int b2 = buckets[i + 2];
      const int b3 = buckets[i + 3];
      int32_t dots[4];
      simd::DotPolicyHiddenx4(
          hl_.data(), hl_packed_.data(),
          net_->out_w + static_cast<size_t>(b0) * half,
          net_->out_w + static_cast<size_t>(b1) * half,
          net_->out_w + static_cast<size_t>(b2) * half,
          net_->out_w + static_cast<size_t>(b3) * half,
          half, dots);
      logits[i] = (static_cast<float>(dots[0]) * inv_scale +
                   static_cast<float>(net_->out_b[b0])) * inv_qb;
      logits[i + 1] = (static_cast<float>(dots[1]) * inv_scale +
                       static_cast<float>(net_->out_b[b1])) * inv_qb;
      logits[i + 2] = (static_cast<float>(dots[2]) * inv_scale +
                       static_cast<float>(net_->out_b[b2])) * inv_qb;
      logits[i + 3] = (static_cast<float>(dots[3]) * inv_scale +
                       static_cast<float>(net_->out_b[b3])) * inv_qb;
    }
    for (; i < n; ++i) {
      const int bk = buckets[i];
      const int8_t* row = net_->out_w + static_cast<size_t>(bk) * half;
      const int32_t dot =
          simd::DotPolicyHiddenx1(hl_.data(), hl_packed_.data(), row, half);
      const float pre = static_cast<float>(dot) * inv_scale +
                        static_cast<float>(net_->out_b[bk]);
      logits[i] = pre * inv_qb;
    }
    return;
  }

  const int h2 = net_->h2();
  const float inv_scale = 1.0f / static_cast<float>(kQA * kDenseQW);
  const bool use_feats = net_->has_move_feats();
  const bool see = net_->see_doubling();
  int buckets[lczero::kMaxLegalMoves];
  uint32_t masks[lczero::kMaxLegalMoves];
  for (int i = 0; i < n; ++i) {
    const Move m = moves[i];
    const int base_bk = MoveBucket(board, mb_ctx_, m);
    const bool see_good = (see || use_feats) ? MoveSeeGood(board, m) : false;
    buckets[i] = see ? (base_bk + (see_good ? kNumBuckets : 0)) : base_bk;
    if (use_feats) {
      const bool check = MoveGivesCheck(board, mb_ctx_, m);
      masks[i] = MoveTacticalMask(board, mb_ctx_, tact_ctx_, m, check, see_good);
    }
  }
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    if (i + 4 < n) {
      const int p_end = (i + 8 < n) ? (i + 8) : n;
      for (int p = i + 4; p < p_end; ++p) {
        const int8_t* next_row =
            net_->out_w + static_cast<size_t>(buckets[p]) * h2;
        for (int off = 0; off < h2; off += 128) simd::Prefetch(next_row + off);
      }
    }
    const int b0 = buckets[i];
    const int b1 = buckets[i + 1];
    const int b2 = buckets[i + 2];
    const int b3 = buckets[i + 3];
    int32_t dots[4];
    simd::DotI8I8x4(h2_i8_.data(),
                    net_->out_w + static_cast<size_t>(b0) * h2,
                    net_->out_w + static_cast<size_t>(b1) * h2,
                    net_->out_w + static_cast<size_t>(b2) * h2,
                    net_->out_w + static_cast<size_t>(b3) * h2,
                    h2, dots);
    logits[i + 0] = static_cast<float>(dots[0] + net_->out_b_i32[b0]) * inv_scale;
    logits[i + 1] = static_cast<float>(dots[1] + net_->out_b_i32[b1]) * inv_scale;
    logits[i + 2] = static_cast<float>(dots[2] + net_->out_b_i32[b2]) * inv_scale;
    logits[i + 3] = static_cast<float>(dots[3] + net_->out_b_i32[b3]) * inv_scale;
    if (use_feats) {
      logits[i + 0] += SumTacticalScores(masks[i + 0], feat_scores_);
      logits[i + 1] += SumTacticalScores(masks[i + 1], feat_scores_);
      logits[i + 2] += SumTacticalScores(masks[i + 2], feat_scores_);
      logits[i + 3] += SumTacticalScores(masks[i + 3], feat_scores_);
    }
  }
  for (; i < n; ++i) {
    const int bk = buckets[i];
    const int8_t* row = net_->out_w + static_cast<size_t>(bk) * h2;
    const int32_t dot = simd::DotI8I8x1(h2_i8_.data(), row, h2);
    float v = static_cast<float>(dot + net_->out_b_i32[bk]) * inv_scale;
    if (use_feats) v += SumTacticalScores(masks[i], feat_scores_);
    logits[i] = v;
  }
}

void PolicyScratch::LogitsBatch(const ShogiBoard* boards,
                                const MoveList* move_lists, int count,
                                float* const* logits_out) {
  if (!net_->is_deep_trunk() || count <= 1) {
    for (int i = 0; i < count; ++i) {
      Logits(boards[i], move_lists[i], logits_out[i]);
    }
    return;
  }

  const int half = l1_ / 2;
  const int h1 = net_->h1();
  const int h2 = net_->h2();
  const size_t stride = static_cast<size_t>(l1_);
  const float inv_scale = 1.0f / static_cast<float>(kQA * kDenseQW);
  const bool use_feats = net_->has_move_feats();
  const bool see = net_->see_doubling();

  for (int base = 0; base < count; base += kMaxEvalBatch) {
    const int B = std::min(kMaxEvalBatch, count - base);

    for (int b = 0; b < B; ++b) {
      ++expansions_;
      PolicyFeatures(boards[base + b], &feats_);
      for (int i = 0; i < feats_.n; ++i) {
        simd::Prefetch(net_->l1_w + feats_.idx[i] * stride);
      }
      rows_ += static_cast<uint64_t>(feats_.n);
      simd::AccumulatePairwise(net_->l1_b, l1_, net_->l1_w, stride, feats_.idx,
                               feats_.n, kQA, 7, hl_.data());
      int8_t* dst = batch_act_i8_.data() + static_cast<size_t>(b) * half;
      for (int i = 0; i < half; ++i) {
        dst[i] = static_cast<int8_t>(std::min<int16_t>(hl_[i], 127));
      }
    }

    // Batched H1 GEMM (512-bit SME SMOPA when B >= 2).
    simd::GemmI8I8(batch_act_i8_.data(), net_->h1_w, net_->h1_w_packed(),
                   batch_acc_i32_.data(), B, h1, half);
    for (int b = 0; b < B; ++b) {
      const int32_t* acc = batch_acc_i32_.data() + static_cast<size_t>(b) * h1;
      int8_t* dst = batch_h1_i8_.data() + static_cast<size_t>(b) * h1;
      for (int j = 0; j < h1; ++j) {
        const int32_t c = std::clamp((acc[j] + net_->h1_b[j] + 32) >> kDenseShift, 0, kQA);
        dst[j] = static_cast<int8_t>(std::min((c * c) >> 7, 127));
      }
    }

    // Batched H2 GEMM (512-bit SME SMOPA when B >= 2).
    simd::GemmI8I8(batch_h1_i8_.data(), net_->h2_w, net_->h2_w_packed(),
                   batch_acc_i32_.data(), B, h2, h1);
    for (int b = 0; b < B; ++b) {
      const int32_t* acc = batch_acc_i32_.data() + static_cast<size_t>(b) * h2;
      int8_t* dst = batch_h2_i8_.data() + static_cast<size_t>(b) * h2;
      for (int j = 0; j < h2; ++j) {
        const int32_t c = std::clamp((acc[j] + net_->h2_b[j] + 32) >> kDenseShift, 0, kQA);
        dst[j] = static_cast<int8_t>(std::min((c * c) >> 7, 127));
      }
    }

    // Per-board sparse move readout + optional tactical feature bonus.
    int buckets[lczero::kMaxLegalMoves];
    uint32_t masks[lczero::kMaxLegalMoves];
    float fscores[kPolicyMoveFeats];
    for (int b = 0; b < B; ++b) {
      const ShogiBoard& board = boards[base + b];
      const MoveList& moves = move_lists[base + b];
      float* logits = logits_out[base + b];
      const int8_t* h2_row = batch_h2_i8_.data() + static_cast<size_t>(b) * h2;
      const int n = moves.size();
      const MoveBucketContext mb_ctx = MakeMoveBucketContext(board);
      MoveTacticalContext tact_ctx;
      if (use_feats) {
        tact_ctx = MakeMoveTacticalContext(board, mb_ctx);
        for (int f = 0; f < kPolicyMoveFeats; ++f) {
          const int32_t dot =
              simd::DotI8I8x1(h2_row, net_->mv_w + static_cast<size_t>(f) * h2, h2);
          fscores[f] = static_cast<float>(dot + net_->mv_b[f]) * inv_scale;
        }
      }
      for (int i = 0; i < n; ++i) {
        const Move m = moves[i];
        const int base_bk = MoveBucket(board, mb_ctx, m);
        const bool see_good = (see || use_feats) ? MoveSeeGood(board, m) : false;
        buckets[i] = see ? (base_bk + (see_good ? kNumBuckets : 0)) : base_bk;
        if (use_feats) {
          const bool check = MoveGivesCheck(board, mb_ctx, m);
          masks[i] = MoveTacticalMask(board, mb_ctx, tact_ctx, m, check, see_good);
        }
      }
      int i = 0;
      for (; i + 4 <= n; i += 4) {
        if (i + 4 < n) {
          const int p_end = (i + 8 < n) ? (i + 8) : n;
          for (int p = i + 4; p < p_end; ++p) {
            const int8_t* next_row =
                net_->out_w + static_cast<size_t>(buckets[p]) * h2;
            for (int off = 0; off < h2; off += 128) simd::Prefetch(next_row + off);
          }
        }
        const int b0 = buckets[i];
        const int b1 = buckets[i + 1];
        const int b2 = buckets[i + 2];
        const int b3 = buckets[i + 3];
        int32_t dots[4];
        simd::DotI8I8x4(h2_row,
                        net_->out_w + static_cast<size_t>(b0) * h2,
                        net_->out_w + static_cast<size_t>(b1) * h2,
                        net_->out_w + static_cast<size_t>(b2) * h2,
                        net_->out_w + static_cast<size_t>(b3) * h2,
                        h2, dots);
        logits[i + 0] = static_cast<float>(dots[0] + net_->out_b_i32[b0]) * inv_scale;
        logits[i + 1] = static_cast<float>(dots[1] + net_->out_b_i32[b1]) * inv_scale;
        logits[i + 2] = static_cast<float>(dots[2] + net_->out_b_i32[b2]) * inv_scale;
        logits[i + 3] = static_cast<float>(dots[3] + net_->out_b_i32[b3]) * inv_scale;
        if (use_feats) {
          logits[i + 0] += SumTacticalScores(masks[i + 0], fscores);
          logits[i + 1] += SumTacticalScores(masks[i + 1], fscores);
          logits[i + 2] += SumTacticalScores(masks[i + 2], fscores);
          logits[i + 3] += SumTacticalScores(masks[i + 3], fscores);
        }
      }
      for (; i < n; ++i) {
        const int bk = buckets[i];
        const int8_t* row = net_->out_w + static_cast<size_t>(bk) * h2;
        const int32_t dot = simd::DotI8I8x1(h2_row, row, h2);
        float v = static_cast<float>(dot + net_->out_b_i32[bk]) * inv_scale;
        if (use_feats) v += SumTacticalScores(masks[i], fscores);
        logits[i] = v;
      }
    }
  }
}

}  // namespace jhbr5::nnue
