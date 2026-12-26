// JHBR5 NNUE — value network (docs/DESIGN.md §3).

#pragma once

#include <cstdint>
#include <string>

#include "nnue/aligned.h"
#include "nnue/features.h"
#include "nnue/net_format.h"
#include "nnue/types.h"

namespace jhbr5::nnue {

// Shared, read-only weights.
class ValueNet {
 public:
  bool Load(const std::string& path, std::string* err);

  int l1() const { return l1_; }
  int l2() const { return l2_; }
  int l3() const { return l3_; }
  int qb() const { return qb_; }
  EkMode ek_mode() const { return ek_mode_; }
  bool has_ek_features() const { return ek_mode_ != EkMode::kNone; }
  bool has_l2_skip() const { return has_l2_skip_; }
  bool has_mlh() const { return has_mlh_; }
  bool is_int8_trunk() const { return int8_trunk_; }
  int num_res_blocks() const { return num_res_blocks_; }
  bool is_spatial_trunk() const { return spatial_trunk_; }
  int sp_channels() const { return sp_channels_; }
  int sp_blocks() const { return sp_blocks_; }
  int fuse_h() const { return fuse_h_; }

  const int8_t* a_w = nullptr;      // [kGroupAInputs][l1]
  const int16_t* a_b = nullptr;     // [l1]
  const int8_t* b_w = nullptr;      // [kGroupBInputs / FS4 / FS3][l1]
  const int16_t* b_b = nullptr;     // [l1]
  // Legacy FS5/FS4/FS3 dense trunk (int16 L2 + f32 L3):
  const int16_t* l2_w = nullptr;    // [kValueStacks][l2][3 * l1 / 2]
  const int16_t* l2_b = nullptr;    // [kValueStacks][l2]
  const float* l3_w = nullptr;      // [kValueStacks][l3][l2]
  const float* l3_b = nullptr;      // [kValueStacks][l3]
  // FS6 INT8 residual trunk (int8 L2 + num_res_blocks x 2-layer int8 res blocks):
  const int8_t* l2_w_i8 = nullptr;                        // [kValueStacks][l2][3 * l1 / 2]
  const int32_t* l2_b_i32 = nullptr;                      // [kValueStacks][l2]
  const int8_t* res_w1[kMaxValueResBlocks]{};             // [kValueStacks][l2][l2]
  const int32_t* res_b1[kMaxValueResBlocks]{};            // [kValueStacks][l2]
  const int8_t* res_w2[kMaxValueResBlocks]{};             // [kValueStacks][l2][l2]
  const int32_t* res_b2[kMaxValueResBlocks]{};            // [kValueStacks][l2]
  // Packed GEMM buffers (populated once at Load() when int8_trunk_ is true):
  const int8_t* l2_w_packed(int stack) const {
    return l2_w_packed_.data() + static_cast<size_t>(stack) * l2_packed_stride_;
  }
  const int8_t* res_w1_packed(int r, int stack) const {
    return res_w1_packed_[r].data() + static_cast<size_t>(stack) * res_packed_stride_;
  }
  const int8_t* res_w2_packed(int r, int stack) const {
    return res_w2_packed_[r].data() + static_cast<size_t>(stack) * res_packed_stride_;
  }
  const int8_t* l2_w_sparse(int stack) const {
    return l2_sparse_stride_
               ? (l2_w_sparse_.data() + static_cast<size_t>(stack) * l2_sparse_stride_)
               : nullptr;
  }
  const int8_t* res_w1_sparse(int r, int stack) const {
    return res_sparse_stride_
               ? (res_w1_sparse_[r].data() + static_cast<size_t>(stack) * res_sparse_stride_)
               : nullptr;
  }
  const int8_t* res_w2_sparse(int r, int stack) const {
    return res_sparse_stride_
               ? (res_w2_sparse_[r].data() + static_cast<size_t>(stack) * res_sparse_stride_)
               : nullptr;
  }

  // FS7 81-square Spatial Token-Mixer tensors:
  const int16_t* sp_sq_emb = nullptr;                      // [kSpatialSqTokens][sp_channels]
  const int16_t* sp_pos_emb = nullptr;                     // [kSpatialTokens][sp_channels]
  const int16_t* sp_hand_emb = nullptr;                    // [kHandSlots][sp_channels]
  const int16_t* sp_ctx_emb = nullptr;                     // [kSpatialCtxInputs][sp_channels]
  const int8_t* sp_tok_w[kMaxSpatialBlocks]{};             // [81][81] (unpadded in file)
  const int32_t* sp_tok_b[kMaxSpatialBlocks]{};            // [81]
  const int8_t* sp_dw_w[kMaxSpatialBlocks]{};              // [sp_channels][9]
  const int32_t* sp_dw_b[kMaxSpatialBlocks]{};             // [sp_channels]
  const int8_t* sp_ch1_w[kMaxSpatialBlocks]{};             // [2*sp_channels][sp_channels]
  const int32_t* sp_ch1_b[kMaxSpatialBlocks]{};            // [2*sp_channels]
  const int8_t* sp_ch2_w[kMaxSpatialBlocks]{};             // [sp_channels][2*sp_channels]
  const int32_t* sp_ch2_b[kMaxSpatialBlocks]{};            // [sp_channels]
  const int8_t* fuse_w = nullptr;                          // [kValueStacks][fuse_h][l2 + 4*sp_channels]
  const int32_t* fuse_b = nullptr;                         // [kValueStacks][fuse_h]
  const int8_t* sp_tok_w_pad(int b) const { return sp_tok_w_pad_[b].data(); }
  const int8_t* sp_tok_w_packed(int b) const { return sp_tok_w_packed_[b].data(); }
  const int8_t* sp_dw_w_k(int b) const { return sp_dw_w_k_[b].data(); }
  const int8_t* sp_ch1_w_packed(int b) const { return sp_ch1_w_packed_[b].data(); }
  const int8_t* sp_ch2_w_packed(int b) const { return sp_ch2_w_packed_[b].data(); }
  const int8_t* fuse_w_packed(int stack) const {
    return fuse_w_packed_.data() + static_cast<size_t>(stack) * fuse_packed_stride_;
  }
  const int8_t* fuse_w_sparse(int stack) const {
    return fuse_sparse_stride_
               ? (fuse_w_sparse_.data() + static_cast<size_t>(stack) * fuse_sparse_stride_)
               : nullptr;
  }

  const float* l4_w = nullptr;      // [kValueStacks][3][l3 or l2 or fuse_h]
  const float* l4_b = nullptr;      // [kValueStacks][3]
  const float* l2_skip_w = nullptr; // optional [kValueStacks][3][l2]
  const float* mlh_w = nullptr;     // optional [kValueStacks][1][l3 or l2]
  const float* mlh_b = nullptr;     // optional [kValueStacks][1]
  const int16_t* pst = nullptr;     // [kNumSlots][3]

 private:
  NetFile file_;
  int l1_ = 0;
  int l2_ = 0;
  int l3_ = 0;
  int qb_ = 0;
  EkMode ek_mode_ = EkMode::kFs5;
  bool has_l2_skip_ = false;
  bool has_mlh_ = false;
  bool int8_trunk_ = false;
  int num_res_blocks_ = 0;
  bool spatial_trunk_ = false;
  int sp_channels_ = 0;
  int sp_blocks_ = 0;
  int fuse_h_ = 0;
  size_t l2_packed_stride_ = 0;
  size_t res_packed_stride_ = 0;
  size_t l2_sparse_stride_ = 0;
  size_t res_sparse_stride_ = 0;
  size_t fuse_packed_stride_ = 0;
  size_t fuse_sparse_stride_ = 0;
  AlignedBuffer<int8_t> l2_w_packed_;
  AlignedBuffer<int8_t> res_w1_packed_[kMaxValueResBlocks];
  AlignedBuffer<int8_t> res_w2_packed_[kMaxValueResBlocks];
  AlignedBuffer<int8_t> l2_w_sparse_;
  AlignedBuffer<int8_t> res_w1_sparse_[kMaxValueResBlocks];
  AlignedBuffer<int8_t> res_w2_sparse_[kMaxValueResBlocks];
  AlignedBuffer<int8_t> sp_tok_w_pad_[kMaxSpatialBlocks];
  AlignedBuffer<int8_t> sp_tok_w_packed_[kMaxSpatialBlocks];
  AlignedBuffer<int8_t> sp_dw_w_k_[kMaxSpatialBlocks];  // [9][sp_channels]
  AlignedBuffer<int8_t> sp_ch1_w_packed_[kMaxSpatialBlocks];
  AlignedBuffer<int8_t> sp_ch2_w_packed_[kMaxSpatialBlocks];
  AlignedBuffer<int8_t> fuse_w_packed_;
  AlignedBuffer<int8_t> fuse_w_sparse_;
};

// Per-thread state: finny caches for the two frames plus work buffers.
class ValueScratch {
 public:
  explicit ValueScratch(const ValueNet& net);

  Wdl Evaluate(const ShogiBoard& board);
  void EvaluateBatch(const ShogiBoard* boards, int count, Wdl* out);

  // Forget all cached accumulators (e.g. after loading a new net).
  void Reset();

  // Row-update statistics since the last Reset() (for bench/diagnostics).
  uint64_t rows_a() const { return rows_a_; }
  uint64_t rows_b() const { return rows_b_; }
  uint64_t evals() const { return evals_; }

 private:
  const int16_t* RefreshFrame(const ShogiBoard& board, Color p);
  Wdl EvaluateSpatial(const ShogiBoard& board);

  const ValueNet* net_;
  int l1_;
  AlignedBuffer<int16_t> cache_acc_;  // [2][kKingBuckets][l1]
  FrameState state_[2][kKingBuckets];
  AlignedBuffer<int16_t> acc_b_;      // [l1]
  AlignedBuffer<int16_t> act_;        // [3 * l1 / 2]
  // FS6 batched INT8 trunk buffers (allocated only when net_->is_int8_trunk()):
  AlignedBuffer<int8_t> batch_act_;     // [kMaxEvalBatch][3 * l1 / 2]
  AlignedBuffer<int8_t> batch_gather_;  // [kMaxEvalBatch][3 * l1 / 2]
  AlignedBuffer<int8_t> batch_h0_;      // [kMaxEvalBatch][l2]
  AlignedBuffer<int8_t> batch_h_;       // [kMaxEvalBatch][l2]
  AlignedBuffer<int8_t> batch_mid_;     // [kMaxEvalBatch][l2]
  AlignedBuffer<int32_t> batch_acc_;    // [kMaxEvalBatch][l2]
  // FS7 spatial mixer scratch buffers (allocated only when net_->is_spatial_trunk()):
  AlignedBuffer<int8_t> sp_act_;        // [3 * l1 / 2]
  AlignedBuffer<int8_t> sp_sfeat_;      // [l2]
  AlignedBuffer<int8_t> sp_x_;          // [81 * C]
  AlignedBuffer<int8_t> sp_h_;          // [81 * C]
  AlignedBuffer<int8_t> sp_xt_;         // [C * 96]
  AlignedBuffer<int8_t> sp_xpad_;       // [11 * 11 * C] zero-bordered 9x9 grid
  AlignedBuffer<int8_t> sp_mid_;        // [81 * 2 * C]
  AlignedBuffer<int32_t> sp_acc_;       // [max(C * 96, 81 * 2 * C, l2, fuse_h)]
  AlignedBuffer<int32_t> sp_acc_t_;     // [81 * C] transposed tok_lin output
  AlignedBuffer<int8_t> sp_fused_;      // [l2 + 4 * C]
  AlignedBuffer<int8_t> sp_fh_;         // [fuse_h]
  FeatureList<kMaxActivePolicy> sp_p_feats_;
  FeatureList<128> adds_, subs_;
  FeatureList<kMaxActiveB> feats_b_;
  uint64_t rows_a_ = 0, rows_b_ = 0, evals_ = 0;
};

}  // namespace jhbr5::nnue
