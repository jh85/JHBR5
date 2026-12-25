// Static exchange evaluation for shogi (ShogiBoard::SeeGe).
//
// Re-implemented from the well-known swap-list algorithm (Stockfish
// `Position::see_ge`, YaneuraOu `Position::see_ge`, both GPL-3.0) on JHBR3's
// board API; no code copied. Differences from the chess version: drops
// capture nothing and put the dropped piece at risk; promotion adds the
// promotion gain and the promoted piece is the one at risk; pieces recapture
// at their board value (piece values follow YaneuraOu's scale, pawn = 90).
// Pins are ignored, as in YaneuraOu. Attackers are recomputed from the
// current occupancy every iteration, which handles x-rays without bookkeeping.

#include <algorithm>

#include "shogi/board.h"

namespace lczero {

namespace {

// Indexed by PieceType::idx (0 = none).
constexpr int kSeeValue[16] = {
    0,     90,  315, 405, 495, 855, 990,  540,   // -, P, L, N, S, B, R, G
    15000, 540, 540, 540, 540, 945, 1395, 0,     // K, +P, +L, +N, +S, +B, +R
};

constexpr PieceType kAttackerOrder[] = {
    kPawn,   kLance,  kKnight,    kSilver, kGold,   kProPawn, kProLance,
    kProKnight, kProSilver, kBishop, kRook, kHorse, kDragon, kKing,
};

}  // namespace

bool ShogiBoard::SeeGe(Move m, int threshold) const {
  const Square to = m.to();
  Bitboard occ = occupied();
  int swap;
  PieceType landing = kKing;

  if (m.is_drop()) {
    swap = -threshold;
    landing = m.drop_piece();
  } else {
    const PieceType moved = piece_on(m.from()).GetType();
    swap = kSeeValue[piece_on(to).GetType().idx] - threshold;
    landing = moved;
    if (m.is_promotion()) {
      landing = moved.Promote();
      swap += kSeeValue[landing.idx] - kSeeValue[moved.idx];
    }
    occ.Clear(m.from());
  }
  if (swap < 0) return false;

  swap = kSeeValue[landing.idx] - swap;
  if (swap <= 0) return true;

  occ.Clear(to);
  Color stm = side_to_move_;
  int res = 1;

  while (true) {
    stm = ~stm;
    const Bitboard attackers = AttackersTo(to, occ, stm) & occ;
    if (attackers.Empty()) break;
    res ^= 1;

    PieceType chosen = kKing;
    Bitboard bb;
    for (PieceType pt : kAttackerOrder) {
      bb = attackers & pieces(stm, pt);
      if (bb.Any()) {
        chosen = pt;
        break;
      }
    }
    if (chosen == kKing) {
      // Capturing with the king is only possible if nothing recaptures.
      const Bitboard opp = AttackersTo(to, occ, ~stm) & occ;
      return opp.Any() ? (res ^ 1) : res;
    }
    swap = kSeeValue[chosen.idx] - swap;
    if (swap < res) break;
    occ.Clear(bb.Peek());
  }
  return res != 0;
}

int ShogiBoard::GenerateWinningCaptures(int see_threshold, int max_branch,
                                        Move* out) const {
  if (max_branch <= 0 || InCheck()) return 0;
  const int cap_limit = std::min(max_branch, 8);

  const Color us = side_to_move_;
  const Color them = ~us;
  const Bitboard occ = occupied();
  // Exclude enemy king (cannot be captured in legal play).
  const Bitboard enemy = pieces(them) & ~pieces(them, kKing);
  if (enemy.Empty()) return 0;

  const Square ksq = king_sq_[us];
  const Bitboard occ_without_king = occ ^ ShogiTables::SquareBB[ksq.as_idx()];

  bool pinned_ready = false;
  Bitboard pinned = Bitboard::Zero();
  auto get_pinned = [&]() -> const Bitboard& {
    if (!pinned_ready) {
      pinned = ComputeBlockersForKing(us) & pieces(us);
      pinned_ready = true;
    }
    return pinned;
  };

  int scores[8];
  int count = 0;

  auto consider = [&](Square from, Square to, PieceType pt) {
    const PieceType victim = piece_on(to).GetType();
    const bool can_pro =
        pt.CanPromote() && (from.InPromotionZone(us) || to.InPromotionZone(us));
    const int pro_gain =
        can_pro ? (kSeeValue[pt.Promote().idx] - kSeeValue[pt.idx]) : 0;
    const int victim_val = kSeeValue[victim.idx];
    // Fast upper-bound filter: if even an uncontested capture (+ promo) cannot
    // reach see_threshold, skip legality and full SeeGe.
    if (victim_val + pro_gain < see_threshold) return;

    // Exact legality check (caller guarantees !InCheck()): king cannot capture
    // onto an attacked square; pinned pieces must move along the king-pinner line.
    if (pt == kKing) {
      if (IsSquareAttacked(to, occ_without_king, them)) return;
    } else {
      const Bitboard& pin_bb = get_pinned();
      if (pin_bb.Test(from) &&
          !ShogiTables::LineBB[from.as_idx()][ksq.as_idx()].Test(to)) {
        return;
      }
    }

    const Move m = can_pro ? Move::Promotion(from, to) : Move::Normal(from, to);
    if (!SeeGe(m, see_threshold)) return;

    // MVV-LVA score: higher victim (+ promo) first, lower attacker value first.
    // kSeeValue[kKing] = 15000 < 16384 = (1 << 14), so attacker ties break cleanly.
    const int score = ((victim_val + pro_gain) << 14) - kSeeValue[pt.idx];

    if (count < cap_limit) {
      int pos = count++;
      while (pos > 0 && scores[pos - 1] < score) {
        scores[pos] = scores[pos - 1];
        out[pos] = out[pos - 1];
        --pos;
      }
      scores[pos] = score;
      out[pos] = m;
    } else if (score > scores[cap_limit - 1]) {
      int pos = cap_limit - 1;
      while (pos > 0 && scores[pos - 1] < score) {
        scores[pos] = scores[pos - 1];
        out[pos] = out[pos - 1];
        --pos;
      }
      scores[pos] = score;
      out[pos] = m;
    }
  };

  // 1) Bulk pawn captures: shift all own pawns 1 square forward and intersect
  //    with enemy pieces (handles all 9 pawns in two bitwise operations).
  const Bitboard pawns = pieces(us, kPawn);
  if (pawns.Any()) {
    Bitboard pawn_caps =
        (us == BLACK) ? ((pawns & ~ShogiTables::RankBB[0]) >> 1) & enemy
                      : ((pawns & ~ShogiTables::RankBB[8]) << 1) & enemy;
    while (pawn_caps.Any()) {
      const Square to = pawn_caps.Pop();
      const Square from = Square::FromIdx(
          static_cast<uint8_t>(us == BLACK ? to.as_idx() + 1 : to.as_idx() - 1));
      consider(from, to, kPawn);
    }
  }

  // 2) Non-pawn own pieces (~8-11 pieces in typical middlegame).
  Bitboard non_pawns = pieces(us) & ~pawns;
  while (non_pawns.Any()) {
    const Square from = non_pawns.Pop();
    const PieceType pt = piece_on(from).GetType();
    Bitboard hits = PieceAttacks(pt, us, from, occ) & enemy;
    while (hits.Any()) {
      const Square to = hits.Pop();
      consider(from, to, pt);
    }
  }

  return count;
}

}  // namespace lczero
