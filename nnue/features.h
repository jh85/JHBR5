// JHBR5 NNUE — sparse feature extraction for the value and policy networks.
//
// Frames: see docs/DESIGN.md §2. All indices are computed without physically
// rotating the board: squares are mapped with FrameSq()/OwnSq() as they are
// popped from bitboards.
//
//   Group A (value, king-relative, one shared table, two frames):
//     A[ksq_p * kNumSlots + slot_p(piece)]           38 active per frame
//   Group B (value, frame = side to move):
//     absolute slots [0, kNumSlots) and threat pairs
//     kNumSlots + ((owner * kPairsPerOwner + pair(tid, own_from, own_to)) * 16 + class(target))
//   Policy (frame = side to move):
//     ((owner * 14 + tid) * 81 + sq) + kBoardSlots * (attacked_by_them + 2 * defended_by_us)
//     kPolicyBoardInputs + hand slot

#pragma once

#include <cstdint>

#include "nnue/types.h"
#include "shogi/bitboard.h"
#include "shogi/board.h"

namespace jhbr5::nnue {

using lczero::Bitboard;
using lczero::ShogiBoard;

// Board state a finny-table entry was built from. Bitboards are kept in REAL
// coordinates (never rotated); only the owner index is frame-relative.
struct FrameState {
  Bitboard pieces[2][kTypeIds];  // [owner][tid], king rows unused
  uint8_t hand[2][kHandKinds];
  bool initialized = false;
  bool mirrored = false;
};

// King square of frame p, in frame p coordinates (0..80).
int KingFrameSq(const ShogiBoard& board, Color p);

// Canonical horizontally-mirrored king bucket (0..44) and mirror flag.
inline int KingBucket(const ShogiBoard& board, Color p, bool* mirror = nullptr) {
  const int ksq = KingFrameSq(board, p);
  const bool m = ShouldMirrorKingSq(ksq);
  if (mirror) *mirror = m;
  return m ? MirrorSq(ksq) : ksq;
}

// Phase bucket in [0, kValueStacks) for value-net output stack selection.
int ValueBucket(const ShogiBoard& board);

// Horizontal mirror flag for policy features and move buckets (stm king file > 4).
inline bool PolicyMirror(const ShogiBoard& board) {
  return ShouldMirrorKingSq(KingFrameSq(board, board.side_to_move()));
}

// Group A, from scratch. When `include_opp_king` is true (FS5 HalfKA),
// also emits the opponent king slot (owner=1, tid=0).
void GroupAFeatures(const ShogiBoard& board, Color p,
                    FeatureList<kMaxActiveA>* out,
                    bool include_opp_king = true);

// Group A as a diff against `st` (which is updated to the current board).
// Row indices already include the canonical king bucket base and mirroring
// (the caller guarantees `st` belongs to that bucket and mirror flag).
void GroupADiff(const ShogiBoard& board, Color p, FrameState* st,
                FeatureList<128>* adds, FeatureList<128>* subs,
                bool include_opp_king = true);

// Group B, from scratch (frame = side to move). Returns the number of leading
// absolute board+hand slot features (all indices < kNumSlots) so ValueScratch
// can evaluate `pst` without scanning threat/king-zone/entering-king/material features.
// `ek_mode` selects FS5 (default), legacy FS4G, legacy FS4, or legacy FS3.
int GroupBFeatures(const ShogiBoard& board, FeatureList<kMaxActiveB>* out,
                   EkMode ek_mode = EkMode::kFs5);

// Policy inputs (horizontally-mirrored stm frame).
void PolicyFeatures(const ShogiBoard& board,
                    FeatureList<kMaxActivePolicy>* out);

// Squares attacked by at least one piece of colour c (current occupancy).
Bitboard AttackedSquares(const ShogiBoard& board, Color c);

// Dense index of the geometric pair (type, from, to) in the piece's own frame.
int PairIndex(int tid, int own_from, int own_to);

// Squares with index strictly below `idx` (for popcount ranking).
Bitboard BelowMask(int idx);

// Tables (exposed for tests and the feature dump tool).
struct PairTables {
  Bitboard dest[kTypeIds][81];  // empty-board reach of a BLACK piece of type tid
  int off[kTypeIds][81];        // prefix sums, tid-major
  int total = 0;
};
const PairTables& Pairs();

}  // namespace jhbr5::nnue
