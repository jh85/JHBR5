// JHBR5 NNUE — policy network (docs/DESIGN.md §4).

#pragma once

#include <cstdint>
#include <string>

#include "nnue/aligned.h"
#include "nnue/features.h"
#include "nnue/move_buckets.h"
#include "nnue/net_format.h"
#include "nnue/types.h"

namespace jhbr5::nnue {

using lczero::MoveList;

class PolicyNet {
 public:
  bool Load(const std::string& path, std::string* err);

  int l1() const { return l1_; }
  int h1() const { return h1_; }
  int h2() const { return h2_; }
  bool is_deep_trunk() const { return deep_trunk_; }
  bool has_move_feats() const { return has_move_feats_; }
  bool see_doubling() const { return see_; }
  int num_rows() const { return see_ ? kNumBucketsSee : kNumBuckets; }

  const int8_t* l1_w = nullptr;      // [kPolicyInputs][l1]
  const int16_t* l1_b = nullptr;     // [l1]
  // Legacy 1-layer readout:
  const int8_t* out_w = nullptr;     // [num_rows][l1 / 2] (legacy) or [num_rows][h2] (MB4)
  const int16_t* out_b = nullptr;    // [num_rows] (legacy)
  // MB4 2-layer INT8 trunk + optional tactical move-feature head:
  const int8_t* h1_w = nullptr;      // [h1][l1 / 2]
  const int32_t* h1_b = nullptr;     // [h1]
  const int8_t* h2_w = nullptr;      // [h2][h1]
  const int32_t* h2_b = nullptr;     // [h2]
  const int32_t* out_b_i32 = nullptr;// [num_rows] (MB4, scale kQA * kDenseQW)
  const int8_t* mv_w = nullptr;      // optional [kPolicyMoveFeats][h2]
  const int32_t* mv_b = nullptr;     // optional [kPolicyMoveFeats]

  const int8_t* h1_w_packed() const { return h1_w_packed_.data(); }
  const int8_t* h2_w_packed() const { return h2_w_packed_.data(); }
  const int8_t* h1_w_sparse() const {
    return h1_w_sparse_.size() ? h1_w_sparse_.data() : nullptr;
  }
  const int8_t* h2_w_sparse() const {
    return h2_w_sparse_.size() ? h2_w_sparse_.data() : nullptr;
  }

 private:
  NetFile file_;
  int l1_ = 0;
  int h1_ = 0;
  int h2_ = 0;
  bool deep_trunk_ = false;
  bool has_move_feats_ = false;
  bool see_ = false;
  AlignedBuffer<int8_t> h1_w_packed_;
  AlignedBuffer<int8_t> h2_w_packed_;
  AlignedBuffer<int8_t> h1_w_sparse_;
  AlignedBuffer<int8_t> h2_w_sparse_;
};

class PolicyScratch {
 public:
  explicit PolicyScratch(const PolicyNet& net);

  // Computes the hidden vector for `board`; must precede Logit()/Logits().
  void ComputeHidden(const ShogiBoard& board);
  float Logit(const ShogiBoard& board, Move m) const;
  int Bucket(const ShogiBoard& board, Move m) const;

  // Convenience: hidden + one logit per move.
  void Logits(const ShogiBoard& board, const MoveList& moves, float* logits);
  // Batched logits across `count` boards (uses 512-bit SME GemmI8I8 for MB4 trunk).
  void LogitsBatch(const ShogiBoard* boards, const MoveList* move_lists,
                   int count, float* const* logits_out);

  uint64_t expansions() const { return expansions_; }
  uint64_t rows() const { return rows_; }

 private:
  const PolicyNet* net_;
  int l1_;
  AlignedBuffer<int16_t> acc_;        // [l1]
  AlignedBuffer<int16_t> hl_;         // [l1 / 2]
  AlignedBuffer<int8_t> hl_packed_;   // [l1] (lo/hi 7-bit int8 pairs for legacy SDOT/SMMLA)
  // MB4 2-layer INT8 trunk buffers (allocated only when net_->is_deep_trunk()):
  AlignedBuffer<int8_t> act_i8_;      // [l1 / 2]
  AlignedBuffer<int8_t> h1_i8_;       // [h1]
  AlignedBuffer<int8_t> h2_i8_;       // [h2]
  AlignedBuffer<int32_t> acc_i32_;    // [max(h1, h2)]
  AlignedBuffer<int8_t> batch_act_i8_;    // [kMaxEvalBatch][l1 / 2]
  AlignedBuffer<int8_t> batch_h1_i8_;     // [kMaxEvalBatch][h1]
  AlignedBuffer<int8_t> batch_h2_i8_;     // [kMaxEvalBatch][h2]
  AlignedBuffer<int32_t> batch_acc_i32_;  // [kMaxEvalBatch][max(h1, h2)]
  float feat_scores_[kPolicyMoveFeats]{};
  FeatureList<kMaxActivePolicy> feats_;
  MoveBucketContext mb_ctx_{};
  MoveTacticalContext tact_ctx_{};
  uint64_t expansions_ = 0, rows_ = 0;
};

}  // namespace jhbr5::nnue
