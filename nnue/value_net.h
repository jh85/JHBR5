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

  const int8_t* a_w = nullptr;      // [kGroupAInputs][l1]
  const int16_t* a_b = nullptr;     // [l1]
  const int8_t* b_w = nullptr;      // [kGroupBInputs / FS4 / FS3][l1]
  const int16_t* b_b = nullptr;     // [l1]
  const int16_t* l2_w = nullptr;    // [kValueStacks][l2][3 * l1 / 2]
  const int16_t* l2_b = nullptr;    // [kValueStacks][l2]
  const float* l3_w = nullptr;      // [kValueStacks][l3][l2]
  const float* l3_b = nullptr;      // [kValueStacks][l3]
  const float* l4_w = nullptr;      // [kValueStacks][3][l3]
  const float* l4_b = nullptr;      // [kValueStacks][3]
  const float* l2_skip_w = nullptr; // optional [kValueStacks][3][l2]
  const float* mlh_w = nullptr;     // optional [kValueStacks][1][l3]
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

  const ValueNet* net_;
  int l1_;
  AlignedBuffer<int16_t> cache_acc_;  // [2][kKingBuckets][l1]
  FrameState state_[2][kKingBuckets];
  AlignedBuffer<int16_t> acc_b_;      // [l1]
  AlignedBuffer<int16_t> act_;        // [3 * l1 / 2]
  FeatureList<128> adds_, subs_;
  FeatureList<kMaxActiveB> feats_b_;
  uint64_t rows_a_ = 0, rows_b_ = 0, evals_ = 0;
};

}  // namespace jhbr5::nnue
