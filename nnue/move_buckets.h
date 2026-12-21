// JHBR5 NNUE — policy move buckets (docs/DESIGN.md §4.3).
//
// bucket(m) in [0, kNumBuckets): dense (type, from, to) for board moves
// without promotion, then with promotion, then (hand kind, to) for drops, all
// in the side-to-move frame. With SEE doubling the row is
// kNumBuckets * see_good + bucket.

#pragma once

#include <cstddef>

#include "nnue/types.h"
#include "shogi/bitboard.h"
#include "shogi/board.h"

namespace jhbr5::nnue {

using lczero::Move;
using lczero::ShogiBoard;

void InitMoveBuckets();

// Precomputed per-position context for fast move-bucket lookup across all
// legal moves of a position.
struct MoveBucketContext {
  Color stm = BLACK;
  bool mirror = false;
  Square enemy_king = lczero::Square::FromIdx(81);
  Square own_king = lczero::Square::FromIdx(81);
  lczero::Bitboard occ = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_king_ring = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_king_outer = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_drop_targets = lczero::Bitboard::Zero();
  lczero::Bitboard own_king_ring = lczero::Bitboard::Zero();
  lczero::Bitboard dc_blockers = lczero::Bitboard::Zero();
  // Squares from which a piece of type `pt.idx` directly checks `enemy_king`
  // under current `occ` (exact for drops and for board moves whose `from` is
  // not between `to` and `enemy_king`).
  lczero::Bitboard check_sq[15]{};
  // Empty-board sliding check rays from `enemy_king` (for fast x-ray check when
  // a slider moves off `from` along a ray to `enemy_king`).
  lczero::Bitboard slider_check_empty[15]{};
};

MoveBucketContext MakeMoveBucketContext(const ShogiBoard& board);

bool MoveGivesCheck(const ShogiBoard& board, const MoveBucketContext& ctx, Move m);
bool MoveGivesCheck(const ShogiBoard& board, Move m);

int MoveBucket(const ShogiBoard& board, const MoveBucketContext& ctx, Move m);
int MoveBucket(const ShogiBoard& board, Move m);
bool MoveSeeGood(const ShogiBoard& board, Move m);
int MoveBucketSee(const ShogiBoard& board, const MoveBucketContext& ctx, Move m);
int MoveBucketSee(const ShogiBoard& board, Move m);

// Precomputed per-position bitboards for MB4 per-move tactical features
// (kPolicyMoveFeats = 24 bits). Only computed by MB4 PolicyNets and training
// data preparation; legacy 1-layer PolicyNets pay zero overhead.
struct MoveTacticalContext {
  lczero::Bitboard own_attacks = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_attacks = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_majors = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_golds_silvers = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_undefended = lczero::Bitboard::Zero();
  lczero::Bitboard enemy_fork_targets = lczero::Bitboard::Zero();
  lczero::Bitboard own_king_danger_rays = lczero::Bitboard::Zero();
};

MoveTacticalContext MakeMoveTacticalContext(const ShogiBoard& board,
                                            const MoveBucketContext& ctx);
uint32_t MoveTacticalMask(const ShogiBoard& board, const MoveBucketContext& ctx,
                          const MoveTacticalContext& tact, Move m,
                          bool gives_check, bool see_good);
uint32_t MoveTacticalMask(const ShogiBoard& board, const MoveBucketContext& ctx,
                          const MoveTacticalContext& tact, Move m);
uint32_t MoveTacticalMask(const ShogiBoard& board, Move m);

// Raw offset tables for hashing (see features.cc Init()).
const void* BucketOffsetsForHash();
size_t BucketOffsetsBytes();

struct BucketTables {
  lczero::Bitboard plain_dest[kTypeIds][81];
  int plain_off[kTypeIds][81];
  lczero::Bitboard promo_dest[kTypeIds][81];  // only tids 1..6 populated
  int promo_off[kTypeIds][81];
  lczero::Bitboard drop_dest[kHandKinds];
  int drop_off[kHandKinds];
};
const BucketTables& Buckets();

}  // namespace jhbr5::nnue
