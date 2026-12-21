#include "nnue/move_buckets.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

#include "nnue/features.h"

namespace jhbr5::nnue {

using lczero::Bitboard;
using lczero::Square;

namespace {

BucketTables g_b;
// Flat copy of every offset, in a fixed order, for the table hash.
int g_offsets_flat[kTypeIds * 81 * 2 + kHandKinds];

Bitboard RankMask(int rank) { return lczero::ShogiTables::RankBB[rank]; }

}  // namespace

void InitMoveBuckets() {
  const PairTables& pairs = Pairs();
  const Bitboard zone = lczero::ShogiTables::PromotionZoneBB[BLACK];  // ranks 0..2
  const Bitboard rank0 = RankMask(0);
  const Bitboard rank01 = RankMask(0) | RankMask(1);

  int running = 0;
  for (int tid = 0; tid < kTypeIds; ++tid) {
    for (int s = 0; s < 81; ++s) {
      Bitboard dest = pairs.dest[tid][s];
      // Squares where the piece could not stand unpromoted.
      if (tid == 1 || tid == 2) dest = dest & ~rank0;        // P, L
      if (tid == 3) dest = dest & ~rank01;                    // N
      g_b.plain_dest[tid][s] = dest;
      g_b.plain_off[tid][s] = running;
      running += dest.PopCount();
    }
  }
  if (running != kPlainBuckets) {
    std::fprintf(stderr, "nnue: plain buckets %d != %d\n", running, kPlainBuckets);
    std::abort();
  }
  for (int tid = 0; tid < kTypeIds; ++tid) {
    for (int s = 0; s < 81; ++s) {
      Bitboard dest = Bitboard::Zero();
      if (tid >= 1 && tid <= 6) {  // P L N S B R can promote
        const Square from = Square::FromIdx(static_cast<uint8_t>(s));
        dest = zone.Test(from) ? pairs.dest[tid][s] : (pairs.dest[tid][s] & zone);
      }
      g_b.promo_dest[tid][s] = dest;
      g_b.promo_off[tid][s] = running;
      running += dest.PopCount();
    }
  }
  if (running != kPlainBuckets + kPromoBuckets) {
    std::fprintf(stderr, "nnue: promo buckets %d != %d\n",
                 running - kPlainBuckets, kPromoBuckets);
    std::abort();
  }
  for (int h = 0; h < kHandKinds; ++h) {
    Bitboard dest = Bitboard::All();
    if (h == 0 || h == 1) dest = dest & ~rank0;   // P, L
    if (h == 2) dest = dest & ~rank01;            // N
    g_b.drop_dest[h] = dest;
    g_b.drop_off[h] = running;
    running += dest.PopCount();
  }
  if (running != kBaseBuckets) {
    std::fprintf(stderr, "nnue: base buckets %d != %d\n", running, kBaseBuckets);
    std::abort();
  }

  int k = 0;
  for (int tid = 0; tid < kTypeIds; ++tid)
    for (int s = 0; s < 81; ++s) g_offsets_flat[k++] = g_b.plain_off[tid][s];
  for (int tid = 0; tid < kTypeIds; ++tid)
    for (int s = 0; s < 81; ++s) g_offsets_flat[k++] = g_b.promo_off[tid][s];
  for (int h = 0; h < kHandKinds; ++h) g_offsets_flat[k++] = g_b.drop_off[h];
}

const void* BucketOffsetsForHash() { return g_offsets_flat; }
size_t BucketOffsetsBytes() { return sizeof(g_offsets_flat); }
const BucketTables& Buckets() { return g_b; }

MoveBucketContext MakeMoveBucketContext(const ShogiBoard& board) {
  MoveBucketContext ctx;
  ctx.stm = board.side_to_move();
  ctx.mirror = PolicyMirror(board);
  ctx.enemy_king = board.king_square(~ctx.stm);
  ctx.own_king = board.king_square(ctx.stm);
  ctx.occ = board.occupied();
  if (ctx.enemy_king.IsValid()) {
    const int eidx = ctx.enemy_king.as_idx();
    const Color them = ~ctx.stm;
    ctx.enemy_king_ring = lczero::ShogiTables::KingEffectBB[eidx];
    const int ef = eidx / 9;
    const int er = eidx % 9;
    for (int df = -2; df <= 2; ++df) {
      for (int dr = -2; dr <= 2; ++dr) {
        if (df >= -1 && df <= 1 && dr >= -1 && dr <= 1) continue;
        const int nf = ef + df;
        const int nr = er + dr;
        if (nf >= 0 && nf < 9 && nr >= 0 && nr < 9) {
          ctx.enemy_king_outer.Set(Square::FromIdx(static_cast<uint8_t>(nf * 9 + nr)));
        }
      }
    }
    ctx.enemy_drop_targets =
        ctx.enemy_king_ring | board.pieces(them, lczero::kRook) |
        board.pieces(them, lczero::kDragon) |
        board.pieces(them, lczero::kBishop) |
        board.pieces(them, lczero::kHorse);
    ctx.dc_blockers = board.ComputeBlockersForKing(them) & board.pieces(ctx.stm);

    using namespace lczero::ShogiTables;
    const Bitboard zero = Bitboard::Zero();
    const Bitboard lance_att = LanceEffect(them, ctx.enemy_king, ctx.occ);
    const Bitboard bishop_att = BishopEffect(ctx.enemy_king, ctx.occ);
    const Bitboard rook_att = RookEffect(ctx.enemy_king, ctx.occ);
    const Bitboard gold_att = GoldEffectBB[eidx][them];

    ctx.check_sq[lczero::kPawn.idx] = PawnEffectBB[eidx][them];
    ctx.check_sq[lczero::kLance.idx] = lance_att;
    ctx.check_sq[lczero::kKnight.idx] = KnightEffectBB[eidx][them];
    ctx.check_sq[lczero::kSilver.idx] = SilverEffectBB[eidx][them];
    ctx.check_sq[lczero::kBishop.idx] = bishop_att;
    ctx.check_sq[lczero::kRook.idx] = rook_att;
    ctx.check_sq[lczero::kGold.idx] = gold_att;
    ctx.check_sq[lczero::kProPawn.idx] = gold_att;
    ctx.check_sq[lczero::kProLance.idx] = gold_att;
    ctx.check_sq[lczero::kProKnight.idx] = gold_att;
    ctx.check_sq[lczero::kProSilver.idx] = gold_att;
    ctx.check_sq[lczero::kHorse.idx] = bishop_att | HorseStepBB[eidx];
    ctx.check_sq[lczero::kDragon.idx] = rook_att | DragonStepBB[eidx];

    const Bitboard lance_empty = LanceEffect(them, ctx.enemy_king, zero);
    const Bitboard bishop_empty = BishopEffect(ctx.enemy_king, zero);
    const Bitboard rook_empty = RookEffect(ctx.enemy_king, zero);
    ctx.slider_check_empty[lczero::kLance.idx] = lance_empty;
    ctx.slider_check_empty[lczero::kBishop.idx] = bishop_empty;
    ctx.slider_check_empty[lczero::kRook.idx] = rook_empty;
    ctx.slider_check_empty[lczero::kHorse.idx] = bishop_empty;
    ctx.slider_check_empty[lczero::kDragon.idx] = rook_empty;
  }
  if (ctx.own_king.IsValid()) {
    ctx.own_king_ring = lczero::ShogiTables::KingEffectBB[ctx.own_king.as_idx()];
  }
  return ctx;
}

bool MoveGivesCheck(const ShogiBoard& board, const MoveBucketContext& ctx, Move m) {
  if (!ctx.enemy_king.IsValid()) return false;
  const Square to = m.to();
  if (m.is_drop()) {
    return ctx.check_sq[m.drop_piece().idx].Test(to);
  }
  const Square from = m.from();
  PieceType pt = board.piece_on(from).GetType();
  if (m.is_promotion()) pt = pt.Promote();
  if (ctx.check_sq[pt.idx].Test(to)) return true;
  // Rare case: slider moves away along the ray from enemy_king, unblocking its own
  // attack from `from` (e.g., Rook retreats from 5e to 5h with enemy king on 5a).
  if (ctx.slider_check_empty[pt.idx].Test(to) &&
      lczero::ShogiTables::BetweenBB[ctx.enemy_king.as_idx()][to.as_idx()].Test(from)) {
    Bitboard occ_after = ctx.occ;
    occ_after.Clear(from);
    if ((lczero::ShogiTables::BetweenBB[ctx.enemy_king.as_idx()][to.as_idx()] & occ_after).Empty()) {
      return true;
    }
  }
  if (ctx.dc_blockers.Test(from) &&
      !lczero::ShogiTables::LineBB[ctx.enemy_king.as_idx()][from.as_idx()].Test(to)) {
    return true;
  }
  return false;
}

bool MoveGivesCheck(const ShogiBoard& board, Move m) {
  return MoveGivesCheck(board, MakeMoveBucketContext(board), m);
}

int MoveBucket(const ShogiBoard& board, const MoveBucketContext& ctx, Move m) {
  const Color stm = ctx.stm;
  const bool mirror = ctx.mirror;
  const int to = FrameSqM(stm, m.to(), mirror);
  const bool check = MoveGivesCheck(board, ctx, m);
  if (m.is_drop()) {
    const int h = m.drop_piece().idx - 1;
    assert(g_b.drop_dest[h].Test(Square::FromIdx(static_cast<uint8_t>(to))));
    const int drop_base =
        (g_b.drop_off[h] - kBoardBaseBuckets) +
        (g_b.drop_dest[h] & BelowMask(to)).PopCount();
    int zone = 0;
    if (ctx.enemy_king_ring.Test(m.to())) {
      zone = 1;
    } else if (ctx.enemy_king_outer.Test(m.to())) {
      zone = 2;
    } else if (ctx.enemy_drop_targets.Any() &&
               (board.PieceAttacks(m.drop_piece(), stm, m.to(), ctx.occ) &
                ctx.enemy_drop_targets)
                   .Any()) {
      zone = 3;
    } else if (ctx.own_king_ring.Test(m.to())) {
      zone = 4;
    }
    const int drop_ctx = zone * 2 + (check ? 1 : 0);
    return kBoardContextBuckets + drop_ctx * kDropBuckets + drop_base;
  }
  const int tid = TypeId(board.piece_on(m.from()).GetType());
  const int from = FrameSqM(stm, m.from(), mirror);
  const Bitboard& dest = m.is_promotion() ? g_b.promo_dest[tid][from]
                                          : g_b.plain_dest[tid][from];
  const int off = m.is_promotion() ? g_b.promo_off[tid][from]
                                   : g_b.plain_off[tid][from];
  assert(dest.Test(Square::FromIdx(static_cast<uint8_t>(to))));
  const int board_base = off + (dest & BelowMask(to)).PopCount();
  return board_base + (check ? kBoardBaseBuckets : 0);
}

int MoveBucket(const ShogiBoard& board, Move m) {
  return MoveBucket(board, MakeMoveBucketContext(board), m);
}

bool MoveSeeGood(const ShogiBoard& board, Move m) {
  return board.SeeGe(m, kSeeThreshold);
}

int MoveBucketSee(const ShogiBoard& board, const MoveBucketContext& ctx, Move m) {
  return MoveBucket(board, ctx, m) + (MoveSeeGood(board, m) ? kNumBuckets : 0);
}

int MoveBucketSee(const ShogiBoard& board, Move m) {
  return MoveBucket(board, m) + (MoveSeeGood(board, m) ? kNumBuckets : 0);
}

namespace {

Bitboard AllAttacks(const ShogiBoard& board, Color c, Bitboard occ) {
  Bitboard att = Bitboard::Zero();
  Bitboard pcs = board.pieces(c);
  while (pcs.Any()) {
    const Square sq = pcs.Pop();
    const PieceType pt = board.piece_on(sq).GetType();
    att = att | board.PieceAttacks(pt, c, sq, occ);
  }
  return att;
}

}  // namespace

MoveTacticalContext MakeMoveTacticalContext(const ShogiBoard& board,
                                            const MoveBucketContext& ctx) {
  MoveTacticalContext tact;
  const Color stm = ctx.stm;
  const Color them = ~stm;
  tact.own_attacks = AllAttacks(board, stm, ctx.occ);
  tact.enemy_attacks = AllAttacks(board, them, ctx.occ);
  tact.enemy_majors = board.pieces(them, lczero::kRook) |
                      board.pieces(them, lczero::kDragon) |
                      board.pieces(them, lczero::kBishop) |
                      board.pieces(them, lczero::kHorse);
  tact.enemy_golds_silvers = board.pieces(them, lczero::kGold) |
                             board.pieces(them, lczero::kSilver) |
                             board.pieces(them, lczero::kProPawn) |
                             board.pieces(them, lczero::kProLance) |
                             board.pieces(them, lczero::kProKnight) |
                             board.pieces(them, lczero::kProSilver);
  Bitboard enemy_king_bb = Bitboard::Zero();
  if (ctx.enemy_king.IsValid()) enemy_king_bb.Set(ctx.enemy_king);
  tact.enemy_undefended =
      board.pieces(them) & ~tact.enemy_attacks & ~enemy_king_bb;
  tact.enemy_fork_targets =
      enemy_king_bb | tact.enemy_majors | tact.enemy_golds_silvers;

  if (ctx.own_king.IsValid()) {
    const int ok = ctx.own_king.as_idx();
    const Bitboard zero = Bitboard::Zero();
    const Bitboard enemy_bishops =
        board.pieces(them, lczero::kBishop) | board.pieces(them, lczero::kHorse);
    const Bitboard enemy_rooks =
        board.pieces(them, lczero::kRook) | board.pieces(them, lczero::kDragon);
    const Bitboard enemy_lances = board.pieces(them, lczero::kLance);
    Bitboard sliders =
        (lczero::ShogiTables::BishopEffect(ctx.own_king, zero) & enemy_bishops) |
        (lczero::ShogiTables::RookEffect(ctx.own_king, zero) & enemy_rooks) |
        (lczero::ShogiTables::LanceEffect(stm, ctx.own_king, zero) & enemy_lances);
    while (sliders.Any()) {
      const Square ssq = sliders.Pop();
      const Bitboard between = lczero::ShogiTables::BetweenBB[ok][ssq.as_idx()];
      if ((between & ctx.occ).PopCount() <= 1) {
        tact.own_king_danger_rays = tact.own_king_danger_rays | between;
      }
    }
  }
  return tact;
}

uint32_t MoveTacticalMask(const ShogiBoard& board, const MoveBucketContext& ctx,
                          const MoveTacticalContext& tact, Move m,
                          bool gives_check, bool see_good) {
  uint32_t mask = 0;
  const Square to = m.to();
  const bool is_drop = m.is_drop();
  const bool is_capture = !is_drop && ctx.occ.Test(to);
  const bool is_promo = !is_drop && m.is_promotion();
  PieceType pt_after = lczero::kKing;
  Bitboard occ_after = ctx.occ;
  if (is_drop) {
    pt_after = m.drop_piece();
  } else {
    const Square from = m.from();
    pt_after = board.piece_on(from).GetType();
    if (is_promo) pt_after = pt_after.Promote();
    occ_after.Clear(from);
  }
  const Bitboard att = board.PieceAttacks(pt_after, ctx.stm, to, occ_after);

  if (is_drop) mask |= (1u << 0);
  if (is_capture) mask |= (1u << 1);
  if (is_promo) mask |= (1u << 2);
  if (gives_check) mask |= (1u << 3);
  if (see_good) {
    mask |= (1u << 4);
    if (board.SeeGe(m, 100)) mask |= (1u << 5);
  }
  if (ctx.enemy_king_ring.Test(to)) mask |= (1u << 6);
  if (ctx.enemy_king_outer.Test(to)) mask |= (1u << 7);
  if (ctx.own_king_ring.Test(to)) mask |= (1u << 8);
  if (tact.enemy_attacks.Test(to)) mask |= (1u << 9);
  if (tact.own_attacks.Test(to)) mask |= (1u << 10);
  if (!is_drop && tact.enemy_attacks.Test(m.from())) mask |= (1u << 11);
  if ((att & ctx.enemy_king_ring).Any()) mask |= (1u << 12);
  if ((att & ctx.enemy_king_outer).Any()) mask |= (1u << 13);
  if ((att & tact.enemy_majors).Any()) mask |= (1u << 14);
  if ((att & tact.enemy_golds_silvers).Any()) mask |= (1u << 15);
  if ((att & tact.enemy_undefended).Any()) mask |= (1u << 16);
  if ((att & tact.enemy_fork_targets).PopCount() >= 2) mask |= (1u << 17);
  if (ctx.slider_check_empty[pt_after.idx].Test(to)) mask |= (1u << 18);
  if (tact.own_king_danger_rays.Test(to)) mask |= (1u << 19);
  if (is_drop && (pt_after == lczero::kBishop || pt_after == lczero::kRook)) {
    mask |= (1u << 20);
  }
  if (is_drop && (pt_after == lczero::kGold || pt_after == lczero::kSilver)) {
    mask |= (1u << 21);
  }
  if (is_capture && tact.enemy_majors.Test(to)) mask |= (1u << 22);
  if (is_capture && tact.enemy_golds_silvers.Test(to)) mask |= (1u << 23);
  return mask;
}

uint32_t MoveTacticalMask(const ShogiBoard& board, const MoveBucketContext& ctx,
                          const MoveTacticalContext& tact, Move m) {
  return MoveTacticalMask(board, ctx, tact, m, MoveGivesCheck(board, ctx, m),
                          MoveSeeGood(board, m));
}

uint32_t MoveTacticalMask(const ShogiBoard& board, Move m) {
  const MoveBucketContext ctx = MakeMoveBucketContext(board);
  const MoveTacticalContext tact = MakeMoveTacticalContext(board, ctx);
  return MoveTacticalMask(board, ctx, tact, m);
}

}  // namespace jhbr5::nnue
