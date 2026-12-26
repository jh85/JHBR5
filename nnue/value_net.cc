#include "nnue/value_net.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
  spatial_trunk_ = file_.HasTensor("sp_sq_emb");
  int8_trunk_ = !spatial_trunk_ && file_.HasTensor("l2_w", DType::kI8);
  num_res_blocks_ = 0;
  sp_channels_ = 0;
  sp_blocks_ = 0;
  fuse_h_ = 0;
  l2_w = nullptr;
  l2_b = nullptr;
  l3_w = nullptr;
  l3_b = nullptr;
  l2_w_i8 = nullptr;
  l2_b_i32 = nullptr;
  for (int r = 0; r < kMaxValueResBlocks; ++r) {
    res_w1[r] = nullptr;
    res_b1[r] = nullptr;
    res_w2[r] = nullptr;
    res_b2[r] = nullptr;
  }
  sp_sq_emb = nullptr;
  sp_pos_emb = nullptr;
  sp_hand_emb = nullptr;
  sp_ctx_emb = nullptr;
  for (int b = 0; b < kMaxSpatialBlocks; ++b) {
    sp_tok_w[b] = nullptr;
    sp_tok_b[b] = nullptr;
    sp_dw_w[b] = nullptr;
    sp_dw_b[b] = nullptr;
    sp_ch1_w[b] = nullptr;
    sp_ch1_b[b] = nullptr;
    sp_ch2_w[b] = nullptr;
    sp_ch2_b[b] = nullptr;
  }
  fuse_w = nullptr;
  fuse_b = nullptr;

  if (l1_ <= 0 || l1_ % 256 != 0 || h.l1[1] != h.l1[0] || h.l1[2] != h.l1[0] ||
      l2_ <= 0 || l2_ > kMaxValueL2 || h.qa != kQA || h.q_pst != kQPst ||
      qb_ <= 0) {
    *err = path + ": unsupported value-net dimensions";
    return false;
  }
  const auto L1 = static_cast<uint64_t>(l1_);
  const auto L2 = static_cast<uint64_t>(l2_);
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
  pst = file_.TensorAs<int16_t>("pst", DType::kI16, {kNumSlots, 3}, err);
  if (!a_w || !a_b || !b_w || !b_b || !pst) return false;

  if (spatial_trunk_) {
    uint64_t sq_shape[3] = {0, 0, 0};
    if (!file_.TensorShape("sp_sq_emb", DType::kI16, sq_shape) ||
        sq_shape[0] != kSpatialSqTokens || sq_shape[1] == 0 ||
        sq_shape[1] > kMaxSpatialChannels || (sq_shape[1] % 16) != 0) {
      *err = path + ": unsupported FS7 sp_sq_emb shape";
      return false;
    }
    sp_channels_ = static_cast<int>(sq_shape[1]);
    fuse_h_ = l3_;
    if (l2_ % 16 != 0 || fuse_h_ <= 0 || fuse_h_ > kMaxValueL2 ||
        fuse_h_ % 16 != 0 || qb_ != kDenseQW) {
      *err = path + ": unsupported FS7 spatial trunk dimensions";
      return false;
    }
    for (int b = 0; b < kMaxSpatialBlocks; ++b) {
      char nm[16];
      std::snprintf(nm, sizeof(nm), "s%d_tok_w", b);
      if (file_.HasTensor(nm, DType::kI8)) {
        sp_blocks_ = b + 1;
      } else {
        break;
      }
    }
    if (sp_blocks_ <= 0 || sp_blocks_ > kMaxSpatialBlocks) {
      *err = path + ": missing FS7 spatial blocks";
      return false;
    }
    const auto C = static_cast<uint64_t>(sp_channels_);
    const auto FH = static_cast<uint64_t>(fuse_h_);
    const uint64_t fuse_in = L2 + 4 * C;

    l2_w_i8 = file_.TensorAs<int8_t>("l2_w", DType::kI8, {S, L2, half3}, err);
    l2_b_i32 = file_.TensorAs<int32_t>("l2_b", DType::kI32, {S, L2}, err);
    sp_sq_emb = file_.TensorAs<int16_t>("sp_sq_emb", DType::kI16, {kSpatialSqTokens, C}, err);
    sp_pos_emb = file_.TensorAs<int16_t>("sp_pos_emb", DType::kI16, {kSpatialTokens, C}, err);
    sp_hand_emb = file_.TensorAs<int16_t>("sp_hand_emb", DType::kI16, {kHandSlots, C}, err);
    sp_ctx_emb = file_.TensorAs<int16_t>("sp_ctx_emb", DType::kI16, {kSpatialCtxInputs, C}, err);
    fuse_w = file_.TensorAs<int8_t>("fuse_w", DType::kI8, {S, FH, fuse_in}, err);
    fuse_b = file_.TensorAs<int32_t>("fuse_b", DType::kI32, {S, FH}, err);
    l4_w = file_.TensorAs<float>("l4_w", DType::kF32, {S, 3, FH}, err);
    l4_b = file_.TensorAs<float>("l4_b", DType::kF32, {S, 3}, err);
    if (!l2_w_i8 || !l2_b_i32 || !sp_sq_emb || !sp_pos_emb || !sp_hand_emb ||
        !sp_ctx_emb || !fuse_w || !fuse_b || !l4_w || !l4_b) {
      return false;
    }

    // Pack sparse projection (l2_w) and fusion (fuse_w) for B=1 sparse-u8 / GEMM.
    l2_packed_stride_ = simd::GemmPackedBytes(l2_, static_cast<int>(half3));
    l2_w_packed_.Allocate(S * l2_packed_stride_);
    l2_sparse_stride_ = simd::SparseMatVecBytes(l2_, static_cast<int>(half3));
    if (l2_sparse_stride_) l2_w_sparse_.Allocate(S * l2_sparse_stride_);
    fuse_packed_stride_ = simd::GemmPackedBytes(fuse_h_, static_cast<int>(fuse_in));
    fuse_w_packed_.Allocate(S * fuse_packed_stride_);
    fuse_sparse_stride_ = simd::SparseMatVecBytes(fuse_h_, static_cast<int>(fuse_in));
    if (fuse_sparse_stride_) fuse_w_sparse_.Allocate(S * fuse_sparse_stride_);
    for (int s = 0; s < kValueStacks; ++s) {
      const int8_t* w2_s = l2_w_i8 + static_cast<size_t>(s) * L2 * half3;
      simd::PackGemmWeights(w2_s, l2_, static_cast<int>(half3),
                            l2_w_packed_.data() + static_cast<size_t>(s) * l2_packed_stride_);
      if (l2_sparse_stride_) {
        simd::PackSparseMatVecWeights(
            w2_s, l2_, static_cast<int>(half3),
            l2_w_sparse_.data() + static_cast<size_t>(s) * l2_sparse_stride_);
      }
      const int8_t* wf_s = fuse_w + static_cast<size_t>(s) * FH * fuse_in;
      simd::PackGemmWeights(wf_s, fuse_h_, static_cast<int>(fuse_in),
                            fuse_w_packed_.data() + static_cast<size_t>(s) * fuse_packed_stride_);
      if (fuse_sparse_stride_) {
        simd::PackSparseMatVecWeights(
            wf_s, fuse_h_, static_cast<int>(fuse_in),
            fuse_w_sparse_.data() + static_cast<size_t>(s) * fuse_sparse_stride_);
      }
    }

    // Load & pack each SpatialMixerBlock.
    for (int b = 0; b < sp_blocks_; ++b) {
      char n_tw[16], n_tb[16], n_dw[16], n_db[16], n_c1w[16], n_c1b[16], n_c2w[16], n_c2b[16];
      std::snprintf(n_tw, sizeof(n_tw), "s%d_tok_w", b);
      std::snprintf(n_tb, sizeof(n_tb), "s%d_tok_b", b);
      std::snprintf(n_dw, sizeof(n_dw), "s%d_dw_w", b);
      std::snprintf(n_db, sizeof(n_db), "s%d_dw_b", b);
      std::snprintf(n_c1w, sizeof(n_c1w), "s%d_ch1_w", b);
      std::snprintf(n_c1b, sizeof(n_c1b), "s%d_ch1_b", b);
      std::snprintf(n_c2w, sizeof(n_c2w), "s%d_ch2_w", b);
      std::snprintf(n_c2b, sizeof(n_c2b), "s%d_ch2_b", b);
      sp_tok_w[b] = file_.TensorAs<int8_t>(n_tw, DType::kI8, {kSpatialTokens, kSpatialTokens}, err);
      sp_tok_b[b] = file_.TensorAs<int32_t>(n_tb, DType::kI32, {kSpatialTokens}, err);
      sp_dw_w[b] = file_.TensorAs<int8_t>(n_dw, DType::kI8, {C, 9}, err);
      sp_dw_b[b] = file_.TensorAs<int32_t>(n_db, DType::kI32, {C}, err);
      sp_ch1_w[b] = file_.TensorAs<int8_t>(n_c1w, DType::kI8, {2 * C, C}, err);
      sp_ch1_b[b] = file_.TensorAs<int32_t>(n_c1b, DType::kI32, {2 * C}, err);
      sp_ch2_w[b] = file_.TensorAs<int8_t>(n_c2w, DType::kI8, {C, 2 * C}, err);
      sp_ch2_b[b] = file_.TensorAs<int32_t>(n_c2b, DType::kI32, {C}, err);
      if (!sp_tok_w[b] || !sp_tok_b[b] || !sp_dw_w[b] || !sp_dw_b[b] ||
          !sp_ch1_w[b] || !sp_ch1_b[b] || !sp_ch2_w[b] || !sp_ch2_b[b]) {
        return false;
      }

      // Pad tok_w [81][81] -> [96][96] with zeros for 16-aligned GemmI8I8.
      sp_tok_w_pad_[b].Allocate(static_cast<size_t>(kSpatialTokensPad) * kSpatialTokensPad);
      std::memset(sp_tok_w_pad_[b].data(), 0,
                  static_cast<size_t>(kSpatialTokensPad) * kSpatialTokensPad);
      for (int row = 0; row < kSpatialTokens; ++row) {
        std::memcpy(sp_tok_w_pad_[b].data() + static_cast<size_t>(row) * kSpatialTokensPad,
                    sp_tok_w[b] + static_cast<size_t>(row) * kSpatialTokens,
                    kSpatialTokens);
      }
      sp_tok_w_packed_[b].Allocate(
          simd::GemmPackedBytes(kSpatialTokensPad, kSpatialTokensPad));
      simd::PackGemmWeights(sp_tok_w_pad_[b].data(), kSpatialTokensPad,
                            kSpatialTokensPad, sp_tok_w_packed_[b].data());

      sp_ch1_w_packed_[b].Allocate(simd::GemmPackedBytes(2 * sp_channels_, sp_channels_));
      simd::PackGemmWeights(sp_ch1_w[b], 2 * sp_channels_, sp_channels_,
                            sp_ch1_w_packed_[b].data());

      sp_ch2_w_packed_[b].Allocate(simd::GemmPackedBytes(sp_channels_, 2 * sp_channels_));
      simd::PackGemmWeights(sp_ch2_w[b], sp_channels_, 2 * sp_channels_,
                            sp_ch2_w_packed_[b].data());
    }
  } else if (int8_trunk_) {
    num_res_blocks_ = l3_;
    if (l2_ % 16 != 0 || num_res_blocks_ < 0 ||
        num_res_blocks_ > kMaxValueResBlocks || qb_ != kDenseQW) {
      *err = path + ": unsupported FS6 INT8 trunk dimensions";
      return false;
    }
    l2_w_i8 = file_.TensorAs<int8_t>("l2_w", DType::kI8, {S, L2, half3}, err);
    l2_b_i32 = file_.TensorAs<int32_t>("l2_b", DType::kI32, {S, L2}, err);
    if (!l2_w_i8 || !l2_b_i32) return false;
    for (int r = 0; r < num_res_blocks_; ++r) {
      char n_w1[16], n_b1[16], n_w2[16], n_b2[16];
      std::snprintf(n_w1, sizeof(n_w1), "r%d_w1", r);
      std::snprintf(n_b1, sizeof(n_b1), "r%d_b1", r);
      std::snprintf(n_w2, sizeof(n_w2), "r%d_w2", r);
      std::snprintf(n_b2, sizeof(n_b2), "r%d_b2", r);
      res_w1[r] = file_.TensorAs<int8_t>(n_w1, DType::kI8, {S, L2, L2}, err);
      res_b1[r] = file_.TensorAs<int32_t>(n_b1, DType::kI32, {S, L2}, err);
      res_w2[r] = file_.TensorAs<int8_t>(n_w2, DType::kI8, {S, L2, L2}, err);
      res_b2[r] = file_.TensorAs<int32_t>(n_b2, DType::kI32, {S, L2}, err);
      if (!res_w1[r] || !res_b1[r] || !res_w2[r] || !res_b2[r]) return false;
    }
    l4_w = file_.TensorAs<float>("l4_w", DType::kF32, {S, 3, L2}, err);
    l4_b = file_.TensorAs<float>("l4_b", DType::kF32, {S, 3}, err);
    if (!l4_w || !l4_b) return false;

    // Pack GEMM weights once for the active ISA (batched SME/i8mm + B=1 K-major sparse).
    l2_packed_stride_ = simd::GemmPackedBytes(l2_, static_cast<int>(half3));
    l2_w_packed_.Allocate(S * l2_packed_stride_);
    l2_sparse_stride_ = simd::SparseMatVecBytes(l2_, static_cast<int>(half3));
    if (l2_sparse_stride_) l2_w_sparse_.Allocate(S * l2_sparse_stride_);
    for (int s = 0; s < kValueStacks; ++s) {
      const int8_t* w_s = l2_w_i8 + static_cast<size_t>(s) * L2 * half3;
      simd::PackGemmWeights(w_s, l2_, static_cast<int>(half3),
                            l2_w_packed_.data() + static_cast<size_t>(s) * l2_packed_stride_);
      if (l2_sparse_stride_) {
        simd::PackSparseMatVecWeights(
            w_s, l2_, static_cast<int>(half3),
            l2_w_sparse_.data() + static_cast<size_t>(s) * l2_sparse_stride_);
      }
    }
    if (num_res_blocks_ > 0) {
      res_packed_stride_ = simd::GemmPackedBytes(l2_, l2_);
      res_sparse_stride_ = simd::SparseMatVecBytes(l2_, l2_);
      for (int r = 0; r < num_res_blocks_; ++r) {
        res_w1_packed_[r].Allocate(S * res_packed_stride_);
        res_w2_packed_[r].Allocate(S * res_packed_stride_);
        if (res_sparse_stride_) {
          res_w1_sparse_[r].Allocate(S * res_sparse_stride_);
          res_w2_sparse_[r].Allocate(S * res_sparse_stride_);
        }
        for (int s = 0; s < kValueStacks; ++s) {
          const int8_t* w1_s = res_w1[r] + static_cast<size_t>(s) * L2 * L2;
          const int8_t* w2_s = res_w2[r] + static_cast<size_t>(s) * L2 * L2;
          simd::PackGemmWeights(
              w1_s, l2_, l2_,
              res_w1_packed_[r].data() + static_cast<size_t>(s) * res_packed_stride_);
          simd::PackGemmWeights(
              w2_s, l2_, l2_,
              res_w2_packed_[r].data() + static_cast<size_t>(s) * res_packed_stride_);
          if (res_sparse_stride_) {
            simd::PackSparseMatVecWeights(
                w1_s, l2_, l2_,
                res_w1_sparse_[r].data() + static_cast<size_t>(s) * res_sparse_stride_);
            simd::PackSparseMatVecWeights(
                w2_s, l2_, l2_,
                res_w2_sparse_[r].data() + static_cast<size_t>(s) * res_sparse_stride_);
          }
        }
      }
    }
  } else {
    if (l3_ <= 0 || l3_ > kMaxValueL3) {
      *err = path + ": unsupported value-net dimensions";
      return false;
    }
    const auto L3 = static_cast<uint64_t>(l3_);
    l2_w = file_.TensorAs<int16_t>("l2_w", DType::kI16, {S, L2, half3}, err);
    l2_b = file_.TensorAs<int16_t>("l2_b", DType::kI16, {S, L2}, err);
    l3_w = file_.TensorAs<float>("l3_w", DType::kF32, {S, L3, L2}, err);
    l3_b = file_.TensorAs<float>("l3_b", DType::kF32, {S, L3}, err);
    l4_w = file_.TensorAs<float>("l4_w", DType::kF32, {S, 3, L3}, err);
    l4_b = file_.TensorAs<float>("l4_b", DType::kF32, {S, 3}, err);
    if (!l2_w || !l2_b || !l3_w || !l3_b || !l4_w || !l4_b) return false;
  }

  const uint64_t head_in = spatial_trunk_
                               ? static_cast<uint64_t>(fuse_h_)
                               : (int8_trunk_ ? L2 : static_cast<uint64_t>(l3_));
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
    mlh_w = file_.TensorAs<float>("mlh_w", DType::kF32, {S, 1, head_in}, err);
    mlh_b = file_.TensorAs<float>("mlh_b", DType::kF32, {S, 1}, err);
    if (!mlh_w || !mlh_b) return false;
    has_mlh_ = true;
  }
  return true;
}

ValueScratch::ValueScratch(const ValueNet& net)
    : net_(&net),
      l1_(net.l1()),
      cache_acc_(static_cast<size_t>(2) * kKingBuckets * net.l1()),
      acc_b_(net.l1()),
      act_(static_cast<size_t>(3) * net.l1() / 2) {
  if (net.is_int8_trunk()) {
    const size_t n2 = static_cast<size_t>(3) * net.l1() / 2;
    const size_t l2 = static_cast<size_t>(net.l2());
    batch_act_.Allocate(static_cast<size_t>(kMaxEvalBatch) * n2);
    batch_gather_.Allocate(static_cast<size_t>(kMaxEvalBatch) * n2);
    batch_h0_.Allocate(static_cast<size_t>(kMaxEvalBatch) * l2);
    batch_h_.Allocate(static_cast<size_t>(kMaxEvalBatch) * l2);
    batch_mid_.Allocate(static_cast<size_t>(kMaxEvalBatch) * l2);
    batch_acc_.Allocate(static_cast<size_t>(kMaxEvalBatch) * l2);
  } else if (net.is_spatial_trunk()) {
    const size_t n2 = static_cast<size_t>(3) * net.l1() / 2;
    const size_t l2 = static_cast<size_t>(net.l2());
    const size_t C = static_cast<size_t>(net.sp_channels());
    const size_t fh = static_cast<size_t>(net.fuse_h());
    const size_t acc_sz = std::max(
        std::max(C * kSpatialTokensPad, static_cast<size_t>(kSpatialTokens) * 2 * C),
        std::max(l2, fh));
    sp_act_.Allocate(n2);
    sp_sfeat_.Allocate(l2);
    sp_x_.Allocate(static_cast<size_t>(kSpatialTokens) * C);
    sp_h_.Allocate(static_cast<size_t>(kSpatialTokens) * C);
    sp_xt_.Allocate(C * kSpatialTokensPad);
    sp_mid_.Allocate(static_cast<size_t>(kSpatialTokens) * 2 * C);
    sp_acc_.Allocate(acc_sz);
    sp_fused_.Allocate(l2 + 4 * C);
    sp_fh_.Allocate(fh);
  }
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
  if (net_->is_spatial_trunk()) {
    return EvaluateSpatial(board);
  }
  if (net_->is_int8_trunk()) {
    Wdl out;
    EvaluateBatch(&board, 1, &out);
    return out;
  }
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

Wdl ValueScratch::EvaluateSpatial(const ShogiBoard& board) {
  ++evals_;
  const Color stm = board.side_to_move();
  const int16_t* acc_us = RefreshFrame(board, stm);
  const int16_t* acc_them = RefreshFrame(board, ~stm);

  const int n_slots = GroupBFeatures(board, &feats_b_, net_->ek_mode());
  const size_t stride = static_cast<size_t>(l1_);
  for (int i = 0; i < feats_b_.n; ++i) {
    simd::Prefetch(net_->b_w + feats_b_.idx[i] * stride);
  }
  const int half = l1_ / 2;
  const int n2 = 3 * half;
  int16_t* act16 = act_.data();
  simd::PairwiseMul(acc_us, l1_, kQA, 7, act16);
  simd::PairwiseMul(acc_them, l1_, kQA, 7, act16 + half);
  simd::AccumulatePairwise(net_->b_b, l1_, net_->b_w, stride, feats_b_.idx,
                           feats_b_.n, kQA, 7, act16 + 2 * half);
  rows_b_ += static_cast<uint64_t>(feats_b_.n);

  int8_t* sp_act = sp_act_.data();
  for (int i = 0; i < n2; ++i) {
    sp_act[i] = static_cast<int8_t>(std::min<int16_t>(act16[i], 127));
  }

  // PST skip over leading absolute board+hand slots.
  int32_t pst_sum[3] = {0, 0, 0};
  for (int i = 0; i < n_slots; ++i) {
    const int16_t* p = net_->pst + static_cast<size_t>(feats_b_.idx[i]) * 3;
    pst_sum[0] += p[0];
    pst_sum[1] += p[1];
    pst_sum[2] += p[2];
  }

  const int s = ValueBucket(board);
  const int l2 = net_->l2();
  const int C = net_->sp_channels();
  const int fh = net_->fuse_h();

  // Branch A: sparse HalfKA+GroupB projection -> s_feat[l2] (uses MatVecSparseU8 on ARM64).
  const int8_t* l2_w_s = net_->l2_w_i8 + static_cast<size_t>(s) * l2 * n2;
  const int32_t* l2_b_s = net_->l2_b_i32 + static_cast<size_t>(s) * l2;
  int32_t* acc = sp_acc_.data();
  simd::GemmI8I8(sp_act, l2_w_s, net_->l2_w_packed(s), acc, 1, l2, n2,
                 net_->l2_w_sparse(s));
  int8_t* s_feat = sp_sfeat_.data();
  for (int j = 0; j < l2; ++j) {
    const int32_t c = std::clamp((acc[j] + l2_b_s[j] + 32) >> kDenseShift, 0, kQA);
    s_feat[j] = static_cast<int8_t>(std::min((c * c) >> 7, 127));
  }

  // Branch B: 81-square Spatial Token-Mixer from horizontally-mirrored PolicyFeatures.
  PolicyFeatures(board, &sp_p_feats_);
  uint8_t grid_id[kSpatialTokens];
  std::memset(grid_id, kSpatialSqTokens - 1, sizeof(grid_id));
  int own_ksq = 0;
  int opp_ksq = 0;
  int32_t global_acc[kMaxSpatialChannels];
  std::memset(global_acc, 0, static_cast<size_t>(C) * sizeof(int32_t));

  for (int i = 0; i < sp_p_feats_.n; ++i) {
    const int idx = sp_p_feats_.idx[i];
    if (idx < kPolicyBoardInputs) {
      const int flags = idx / kBoardSlots;
      const int rem = idx - flags * kBoardSlots;
      const int piece_id = rem / kSpatialTokens;
      const int msq = rem - piece_id * kSpatialTokens;
      grid_id[msq] = static_cast<uint8_t>(piece_id * 4 + flags);
      if (piece_id == 0) own_ksq = msq;
      else if (piece_id == kTypeIds) opp_ksq = msq;
    } else if (idx < kPolicyOwnKingLocalOff) {
      const int16_t* row = net_->sp_hand_emb + static_cast<size_t>(idx - kPolicyBoardInputs) * C;
      for (int c = 0; c < C; ++c) global_acc[c] += row[c];
    } else {
      const int16_t* row = net_->sp_ctx_emb + static_cast<size_t>(idx - kPolicyOwnKingLocalOff) * C;
      for (int c = 0; c < C; ++c) global_acc[c] += row[c];
    }
  }

  int8_t* x = sp_x_.data();
  constexpr int32_t kEmbRound = 1 << (kSpatialEmbShift - 1);
  for (int sq = 0; sq < kSpatialTokens; ++sq) {
    const int16_t* sq_row = net_->sp_sq_emb + static_cast<size_t>(grid_id[sq]) * C;
    const int16_t* pos_row = net_->sp_pos_emb + static_cast<size_t>(sq) * C;
    int8_t* dst = x + static_cast<size_t>(sq) * C;
    for (int c = 0; c < C; ++c) {
      const int32_t v = (global_acc[c] + static_cast<int32_t>(sq_row[c]) +
                         static_cast<int32_t>(pos_row[c]) + kEmbRound) >>
                        kSpatialEmbShift;
      dst[c] = static_cast<int8_t>(std::clamp(v, 0, 127));
    }
  }

  int8_t* h = sp_h_.data();
  int8_t* xt = sp_xt_.data();
  int8_t* mid = sp_mid_.data();
  for (int blk = 0; blk < net_->sp_blocks(); ++blk) {
    // 1. Transpose x[81][C] -> xt[C][96] (zero-padded cols 81..95).
    for (int c = 0; c < C; ++c) {
      int8_t* xrow = xt + static_cast<size_t>(c) * kSpatialTokensPad;
      for (int sq = 0; sq < kSpatialTokens; ++sq) {
        xrow[sq] = x[static_cast<size_t>(sq) * C + c];
      }
      std::memset(xrow + kSpatialTokens, 0, kSpatialTokensPad - kSpatialTokens);
    }

    // 2. Global 81x81 token mixing via 16-aligned GemmI8I8 (B=C, N=96, K=96).
    simd::GemmI8I8(xt, net_->sp_tok_w_pad(blk), net_->sp_tok_w_packed(blk), acc,
                   C, kSpatialTokensPad, kSpatialTokensPad);

    // 3. 3x3 depthwise local conv on 9x9 grid + residual CReLU -> h[81][C].
    const int32_t* tok_b = net_->sp_tok_b[blk];
    for (int c = 0; c < C; ++c) {
      const int8_t* xrow = xt + static_cast<size_t>(c) * kSpatialTokensPad;
      const int32_t* arow = acc + static_cast<size_t>(c) * kSpatialTokensPad;
      const int8_t* dw = net_->sp_dw_w[blk] + static_cast<size_t>(c) * 9;
      const int32_t dw_b = net_->sp_dw_b[blk][c];
      for (int r = 0; r < 9; ++r) {
        const int r_base = r * 9;
        for (int f = 0; f < 9; ++f) {
          const int sq = r_base + f;
          int32_t dw_acc = 0;
          for (int dr = -1; dr <= 1; ++dr) {
            const int nr = r + dr;
            if (static_cast<unsigned>(nr) >= 9u) continue;
            const int nr_base = nr * 9;
            const int kr_base = (dr + 1) * 3;
            if (f > 0) dw_acc += static_cast<int32_t>(xrow[nr_base + f - 1]) * dw[kr_base + 0];
            dw_acc += static_cast<int32_t>(xrow[nr_base + f]) * dw[kr_base + 1];
            if (f < 8) dw_acc += static_cast<int32_t>(xrow[nr_base + f + 1]) * dw[kr_base + 2];
          }
          const int32_t delta = (arow[sq] + dw_acc + tok_b[sq] + dw_b + 32) >> kDenseShift;
          h[static_cast<size_t>(sq) * C + c] = static_cast<int8_t>(
              std::clamp(static_cast<int32_t>(xrow[sq]) + delta, 0, 127));
        }
      }
    }

    // 4. Channel MLP ch1: h[81][C] -> SCReLU -> mid[81][2C] (M=81 native SME GEMM).
    const int C2 = 2 * C;
    simd::GemmI8I8(h, net_->sp_ch1_w[blk], net_->sp_ch1_w_packed(blk), acc,
                   kSpatialTokens, C2, C);
    const int32_t* c1b = net_->sp_ch1_b[blk];
    for (int sq = 0; sq < kSpatialTokens; ++sq) {
      const int32_t* arow = acc + static_cast<size_t>(sq) * C2;
      int8_t* mrow = mid + static_cast<size_t>(sq) * C2;
      for (int j = 0; j < C2; ++j) {
        const int32_t cv = std::clamp((arow[j] + c1b[j] + 32) >> kDenseShift, 0, kQA);
        mrow[j] = static_cast<int8_t>(std::min((cv * cv) >> 7, 127));
      }
    }

    // 5. Channel MLP ch2: mid[81][2C] -> residual CReLU with h -> x[81][C].
    simd::GemmI8I8(mid, net_->sp_ch2_w[blk], net_->sp_ch2_w_packed(blk), acc,
                   kSpatialTokens, C, C2);
    const int32_t* c2b = net_->sp_ch2_b[blk];
    for (int sq = 0; sq < kSpatialTokens; ++sq) {
      const int32_t* arow = acc + static_cast<size_t>(sq) * C;
      const int8_t* hrow = h + static_cast<size_t>(sq) * C;
      int8_t* xdst = x + static_cast<size_t>(sq) * C;
      for (int c = 0; c < C; ++c) {
        const int32_t delta = (arow[c] + c2b[c] + 32) >> kDenseShift;
        xdst[c] = static_cast<int8_t>(
            std::clamp(static_cast<int32_t>(hrow[c]) + delta, 0, 127));
      }
    }
  }

  // Spatial readout: [s_feat (l2), g_mean (C), g_max (C), k_own (C), k_opp (C)].
  int8_t* fused = sp_fused_.data();
  std::memcpy(fused, s_feat, static_cast<size_t>(l2));
  int8_t* g_mean = fused + l2;
  int8_t* g_max = g_mean + C;
  int8_t* k_own = g_max + C;
  int8_t* k_opp = k_own + C;

  int32_t col_sum[kMaxSpatialChannels];
  int8_t col_max[kMaxSpatialChannels];
  std::memset(col_sum, 0, static_cast<size_t>(C) * sizeof(int32_t));
  std::memset(col_max, 0, static_cast<size_t>(C));
  for (int sq = 0; sq < kSpatialTokens; ++sq) {
    const int8_t* xrow = x + static_cast<size_t>(sq) * C;
    for (int c = 0; c < C; ++c) {
      col_sum[c] += xrow[c];
      if (xrow[c] > col_max[c]) col_max[c] = xrow[c];
    }
  }
  for (int c = 0; c < C; ++c) {
    g_mean[c] = static_cast<int8_t>(std::clamp((col_sum[c] + 40) / kSpatialTokens, 0, 127));
    g_max[c] = col_max[c];
  }
  std::memcpy(k_own, x + static_cast<size_t>(own_ksq) * C, static_cast<size_t>(C));
  std::memcpy(k_opp, x + static_cast<size_t>(opp_ksq) * C, static_cast<size_t>(C));

  // Fusion layer -> sp_fh_[fh].
  const int fuse_in = l2 + 4 * C;
  const int8_t* fw_s = net_->fuse_w + static_cast<size_t>(s) * fh * fuse_in;
  const int32_t* fb_s = net_->fuse_b + static_cast<size_t>(s) * fh;
  simd::GemmI8I8(fused, fw_s, net_->fuse_w_packed(s), acc, 1, fh, fuse_in,
                 net_->fuse_w_sparse(s));
  int8_t* sp_fh = sp_fh_.data();
  for (int j = 0; j < fh; ++j) {
    const int32_t cv = std::clamp((acc[j] + fb_s[j] + 32) >> kDenseShift, 0, kQA);
    sp_fh[j] = static_cast<int8_t>(std::min((cv * cv) >> 7, 127));
  }

  // Float output head: L4 + optional sparse skip + PST + optional MLH.
  const float inv_qa = 1.0f / static_cast<float>(kQA);
  const float inv_qpst = 1.0f / static_cast<float>(kQPst);
  const float* l4_w_s = net_->l4_w + static_cast<size_t>(s) * 3 * fh;
  const float* l4_b_s = net_->l4_b + static_cast<size_t>(s) * 3;
  float z[3];
  for (int k = 0; k < 3; ++k) {
    const float* w = l4_w_s + static_cast<size_t>(k) * fh;
    float sum = 0.0f;
    for (int j = 0; j < fh; ++j) sum += w[j] * static_cast<float>(sp_fh[j]);
    z[k] = l4_b_s[k] + sum * inv_qa;
  }
  if (net_->has_l2_skip()) {
    const float* sw = net_->l2_skip_w + static_cast<size_t>(s) * 3 * l2;
    for (int k = 0; k < 3; ++k) {
      const float* w = sw + static_cast<size_t>(k) * l2;
      float sum = 0.0f;
      for (int j = 0; j < l2; ++j) sum += w[j] * static_cast<float>(s_feat[j]);
      z[k] += sum * inv_qa;
    }
  }
  for (int k = 0; k < 3; ++k) {
    z[k] += static_cast<float>(pst_sum[k]) * inv_qpst;
  }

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
    const float* mw = net_->mlh_w + static_cast<size_t>(s) * fh;
    float sum = 0.0f;
    for (int j = 0; j < fh; ++j) sum += mw[j] * static_cast<float>(sp_fh[j]);
    out.moves_left = std::clamp(net_->mlh_b[s] + sum * inv_qa, 0.0f, 3.0f) * 100.0f;
  }
  return out;
}

void ValueScratch::EvaluateBatch(const ShogiBoard* boards, int count,
                                 Wdl* out) {
  if (!net_->is_int8_trunk()) {
    for (int i = 0; i < count; ++i) {
      out[i] = Evaluate(boards[i]);
    }
    return;
  }

  const int half = l1_ / 2;
  const int n2 = 3 * half;
  const int l2 = net_->l2();
  const int num_res = net_->num_res_blocks();
  const size_t stride = static_cast<size_t>(l1_);
  const float inv_qa = 1.0f / static_cast<float>(kQA);
  const float inv_qpst = 1.0f / static_cast<float>(kQPst);

  for (int base = 0; base < count; base += kMaxEvalBatch) {
    const int B = std::min(kMaxEvalBatch, count - base);
    int bucket_cnt[kValueStacks] = {0};
    int bucket_idx[kValueStacks][kMaxEvalBatch];
    int32_t pst_sums[kMaxEvalBatch][3];

    for (int b = 0; b < B; ++b) {
      ++evals_;
      const ShogiBoard& board = boards[base + b];
      const Color stm = board.side_to_move();
      const int16_t* acc_us = RefreshFrame(board, stm);
      const int16_t* acc_them = RefreshFrame(board, ~stm);

      const int n_slots = GroupBFeatures(board, &feats_b_, net_->ek_mode());
      for (int i = 0; i < feats_b_.n; ++i) {
        simd::Prefetch(net_->b_w + feats_b_.idx[i] * stride);
      }
      int16_t* act16 = act_.data();
      simd::PairwiseMul(acc_us, l1_, kQA, 7, act16);
      simd::PairwiseMul(acc_them, l1_, kQA, 7, act16 + half);
      simd::AccumulatePairwise(net_->b_b, l1_, net_->b_w, stride, feats_b_.idx,
                               feats_b_.n, kQA, 7, act16 + 2 * half);
      rows_b_ += static_cast<uint64_t>(feats_b_.n);

      int8_t* dst = batch_act_.data() + static_cast<size_t>(b) * n2;
      for (int i = 0; i < n2; ++i) {
        dst[i] = static_cast<int8_t>(std::min<int16_t>(act16[i], 127));
      }

      int32_t p0 = 0, p1 = 0, p2 = 0;
      for (int i = 0; i < n_slots; ++i) {
        const int16_t* p = net_->pst + static_cast<size_t>(feats_b_.idx[i]) * 3;
        p0 += p[0];
        p1 += p[1];
        p2 += p[2];
      }
      pst_sums[b][0] = p0;
      pst_sums[b][1] = p1;
      pst_sums[b][2] = p2;

      const int st = ValueBucket(board);
      bucket_idx[st][bucket_cnt[st]++] = b;
    }

    for (int s = 0; s < kValueStacks; ++s) {
      const int bs = bucket_cnt[s];
      if (bs == 0) continue;

      const int8_t* a_ptr = batch_act_.data();
      if (bs != B) {
        for (int r = 0; r < bs; ++r) {
          std::memcpy(batch_gather_.data() + static_cast<size_t>(r) * n2,
                      batch_act_.data() + static_cast<size_t>(bucket_idx[s][r]) * n2,
                      static_cast<size_t>(n2));
        }
        a_ptr = batch_gather_.data();
      }

      // Layer 2: int8[bs][n2] * int8[l2][n2]^T + int32[l2] -> SCReLU -> int8[0..127]
      const int8_t* l2_w_s = net_->l2_w_i8 + static_cast<size_t>(s) * l2 * n2;
      const int32_t* l2_b_s = net_->l2_b_i32 + static_cast<size_t>(s) * l2;
      simd::GemmI8I8(a_ptr, l2_w_s, net_->l2_w_packed(s), batch_acc_.data(), bs, l2, n2,
                     net_->l2_w_sparse(s));
      for (int r = 0; r < bs; ++r) {
        const int32_t* acc = batch_acc_.data() + static_cast<size_t>(r) * l2;
        int8_t* h0 = batch_h0_.data() + static_cast<size_t>(r) * l2;
        for (int j = 0; j < l2; ++j) {
          const int32_t c = std::clamp((acc[j] + l2_b_s[j] + 32) >> kDenseShift, 0, kQA);
          h0[j] = static_cast<int8_t>(std::min((c * c) >> 7, 127));
        }
      }

      int8_t* h_cur = batch_h0_.data();
      if (num_res > 0) {
        if (net_->has_l2_skip()) {
          std::memcpy(batch_h_.data(), batch_h0_.data(),
                      static_cast<size_t>(bs) * l2);
          h_cur = batch_h_.data();
        }
        for (int rb = 0; rb < num_res; ++rb) {
          const int8_t* w1_s = net_->res_w1[rb] + static_cast<size_t>(s) * l2 * l2;
          const int32_t* b1_s = net_->res_b1[rb] + static_cast<size_t>(s) * l2;
          simd::GemmI8I8(h_cur, w1_s, net_->res_w1_packed(rb, s),
                         batch_acc_.data(), bs, l2, l2,
                         net_->res_w1_sparse(rb, s));
          for (int r = 0; r < bs; ++r) {
            const int32_t* acc = batch_acc_.data() + static_cast<size_t>(r) * l2;
            int8_t* mid = batch_mid_.data() + static_cast<size_t>(r) * l2;
            for (int j = 0; j < l2; ++j) {
              const int32_t c = std::clamp((acc[j] + b1_s[j] + 32) >> kDenseShift, 0, kQA);
              mid[j] = static_cast<int8_t>(std::min((c * c) >> 7, 127));
            }
          }

          const int8_t* w2_s = net_->res_w2[rb] + static_cast<size_t>(s) * l2 * l2;
          const int32_t* b2_s = net_->res_b2[rb] + static_cast<size_t>(s) * l2;
          simd::GemmI8I8(batch_mid_.data(), w2_s, net_->res_w2_packed(rb, s),
                         batch_acc_.data(), bs, l2, l2,
                         net_->res_w2_sparse(rb, s));
          for (int r = 0; r < bs; ++r) {
            const int32_t* acc = batch_acc_.data() + static_cast<size_t>(r) * l2;
            int8_t* h_row = h_cur + static_cast<size_t>(r) * l2;
            for (int j = 0; j < l2; ++j) {
              const int32_t delta = (acc[j] + b2_s[j] + 32) >> kDenseShift;
              h_row[j] = static_cast<int8_t>(
                  std::clamp(static_cast<int32_t>(h_row[j]) + delta, 0, 127));
            }
          }
        }
      }

      const float* l4_w_s = net_->l4_w + static_cast<size_t>(s) * 3 * l2;
      const float* l4_b_s = net_->l4_b + static_cast<size_t>(s) * 3;
      const float* skip_w_s =
          net_->has_l2_skip() ? (net_->l2_skip_w + static_cast<size_t>(s) * 3 * l2)
                              : nullptr;
      const float* mlh_w_s =
          net_->has_mlh() ? (net_->mlh_w + static_cast<size_t>(s) * l2) : nullptr;
      const float mlh_b_s = net_->has_mlh() ? net_->mlh_b[s] : 0.0f;

      for (int r = 0; r < bs; ++r) {
        const int orig = bucket_idx[s][r];
        const int8_t* h_row = h_cur + static_cast<size_t>(r) * l2;
        float z[3];
        for (int k = 0; k < 3; ++k) {
          const float* w = l4_w_s + static_cast<size_t>(k) * l2;
          float sum = 0.0f;
          for (int j = 0; j < l2; ++j) {
            sum += w[j] * static_cast<float>(h_row[j]);
          }
          z[k] = l4_b_s[k] + sum * inv_qa;
        }
        if (skip_w_s) {
          const int8_t* h0_row = batch_h0_.data() + static_cast<size_t>(r) * l2;
          for (int k = 0; k < 3; ++k) {
            const float* w = skip_w_s + static_cast<size_t>(k) * l2;
            float sum = 0.0f;
            for (int j = 0; j < l2; ++j) {
              sum += w[j] * static_cast<float>(h0_row[j]);
            }
            z[k] += sum * inv_qa;
          }
        }
        for (int k = 0; k < 3; ++k) {
          z[k] += static_cast<float>(pst_sums[orig][k]) * inv_qpst;
        }
        const float m = std::max(z[0], std::max(z[1], z[2]));
        const float e0 = std::exp(z[0] - m);
        const float e1 = std::exp(z[1] - m);
        const float e2 = std::exp(z[2] - m);
        const float inv = 1.0f / (e0 + e1 + e2);
        Wdl res;
        res.win = e0 * inv;
        res.draw = e1 * inv;
        res.loss = e2 * inv;
        if (mlh_w_s) {
          float sum = 0.0f;
          for (int j = 0; j < l2; ++j) {
            sum += mlh_w_s[j] * static_cast<float>(h_row[j]);
          }
          res.moves_left = std::clamp(mlh_b_s + sum * inv_qa, 0.0f, 3.0f) * 100.0f;
        }
        out[base + orig] = res;
      }
    }
  }
}

}  // namespace jhbr5::nnue
