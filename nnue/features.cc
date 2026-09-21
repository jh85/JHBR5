#include "nnue/features.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

#include "nnue/move_buckets.h"

namespace jhbr5::nnue {

using lczero::Piece;
using lczero::ShogiTables::BishopEffect;
using lczero::ShogiTables::LanceEffect;
using lczero::ShogiTables::RookEffect;

namespace {

PairTables g_pairs;
uint32_t g_feature_set_id = 0;
uint32_t g_feature_set_id_v2 = 0;
uint32_t g_feature_set_id_v4 = 0;
uint32_t g_bucket_table_id[2] = {0, 0};
bool g_initialized = false;

uint32_t Fnv1a(uint32_t h, const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 16777619u;
  }
  return h;
}

uint32_t FnvInt(uint32_t h, int v) { return Fnv1a(h, &v, sizeof(v)); }

// Empty-board reach of a BLACK piece of type `tid` on `sq`.
Bitboard EmptyBoardReach(int tid, Square sq) {
  const PieceType pt = TypeFromId(tid);
  const int i = sq.as_idx();
  const Bitboard zero = Bitboard::Zero();
  using namespace lczero::ShogiTables;
  switch (pt.idx) {
    case lczero::kPawn.idx: return PawnEffectBB[i][BLACK];
    case lczero::kLance.idx: return LanceEffect(BLACK, sq, zero);
    case lczero::kKnight.idx: return KnightEffectBB[i][BLACK];
    case lczero::kSilver.idx: return SilverEffectBB[i][BLACK];
    case lczero::kBishop.idx: return BishopEffect(sq, zero);
    case lczero::kRook.idx: return RookEffect(sq, zero);
    case lczero::kGold.idx:
    case lczero::kProPawn.idx:
    case lczero::kProLance.idx:
    case lczero::kProKnight.idx:
    case lczero::kProSilver.idx: return GoldEffectBB[i][BLACK];
    case lczero::kKing.idx: return KingEffectBB[i];
    case lczero::kHorse.idx: return BishopEffect(sq, zero) | HorseStepBB[i];
    case lczero::kDragon.idx: return RookEffect(sq, zero) | DragonStepBB[i];
    default: return zero;
  }
}

void InitPairs() {
  int running = 0;
  for (int tid = 0; tid < kTypeIds; ++tid) {
    for (int s = 0; s < 81; ++s) {
      g_pairs.dest[tid][s] = EmptyBoardReach(tid, Square::FromIdx(s));
      g_pairs.off[tid][s] = running;
      running += g_pairs.dest[tid][s].PopCount();
    }
  }
  g_pairs.total = running;
  if (running != kPairsPerOwner) {
    std::fprintf(stderr, "nnue: pair table has %d entries, expected %d\n",
                 running, kPairsPerOwner);
    std::abort();
  }
}

}  // namespace

void Init() {
  if (g_initialized) return;
  InitPairs();
  InitMoveBuckets();

  uint32_t h = 2166136261u;
  h = Fnv1a(h, "JHBR5-FS1", 9);
  h = FnvInt(h, kNumSlots);
  h = FnvInt(h, kGroupAInputs);
  h = FnvInt(h, kGroupBInputs);
  h = FnvInt(h, kPolicyInputs);
  h = FnvInt(h, kThreatClasses);
  h = Fnv1a(h, g_pairs.off, sizeof(g_pairs.off));
  g_feature_set_id = h;

  uint32_t h2 = 2166136261u;
  h2 = Fnv1a(h2, "JHBR5-FS2", 9);
  h2 = FnvInt(h2, kNumSlots);
  h2 = FnvInt(h2, kGroupA2Inputs);
  h2 = FnvInt(h2, kGroupBInputs);
  h2 = FnvInt(h2, kPolicy2Inputs);
  h2 = FnvInt(h2, kKingBuckets);
  h2 = FnvInt(h2, kPhaseBuckets);
  h2 = FnvInt(h2, kThreatClasses);
  h2 = Fnv1a(h2, g_pairs.off, sizeof(g_pairs.off));
  g_feature_set_id_v2 = h2;

  uint32_t h4 = 2166136261u;
  h4 = Fnv1a(h4, "JHBR5-FS4", 9);
  h4 = FnvInt(h4, kNumSlots);
  h4 = FnvInt(h4, kGroupAInputs);
  h4 = FnvInt(h4, kGroupB4Inputs);
  h4 = FnvInt(h4, kPolicyInputs);
  h4 = FnvInt(h4, kThreatClasses4);
  h4 = Fnv1a(h4, g_pairs.off, sizeof(g_pairs.off));
  g_feature_set_id_v4 = h4;

  for (int see = 0; see < 2; ++see) {
    uint32_t b = 2166136261u;
    b = Fnv1a(b, "JHBR5-MB1", 9);
    b = FnvInt(b, kNumBuckets);
    b = FnvInt(b, see);
    b = FnvInt(b, kSeeThreshold);
    b = Fnv1a(b, BucketOffsetsForHash(), BucketOffsetsBytes());
    g_bucket_table_id[see] = b;
  }
  g_initialized = true;
}

uint32_t FeatureSetId() {
  assert(g_initialized);
  return g_feature_set_id;
}

uint32_t FeatureSetIdV2() {
  assert(g_initialized);
  return g_feature_set_id_v2;
}

uint32_t FeatureSetIdV4() {
  assert(g_initialized);
  return g_feature_set_id_v4;
}

uint32_t BucketTableId(bool see_doubling) {
  assert(g_initialized);
  return g_bucket_table_id[see_doubling ? 1 : 0];
}

const PairTables& Pairs() { return g_pairs; }

Bitboard BelowMask(int idx) {
  if (idx < lczero::kBBSplit) {
    return Bitboard::FromRaw((UINT64_C(1) << idx) - 1, 0);
  }
  return Bitboard::FromRaw(lczero::kBBMask0,
                           (UINT64_C(1) << (idx - lczero::kBBSplit)) - 1);
}

int PairIndex(int tid, int own_from, int own_to) {
  const Bitboard& dest = g_pairs.dest[tid][own_from];
  assert(dest.Test(Square::FromIdx(static_cast<uint8_t>(own_to))));
  return g_pairs.off[tid][own_from] + (dest & BelowMask(own_to)).PopCount();
}

int KingFrameSq(const ShogiBoard& board, Color p) {
  // Positions without a king (tsume problems, tests) use square 0 so that the
  // mapping stays total; real games always have both kings.
  const Square k = board.king_square(p);
  return k.IsValid() ? FrameSq(p, k) : 0;
}

namespace {

inline PieceType HandKindType(int h) {
  return PieceType::FromIdx(static_cast<uint8_t>(h + 1));
}

}  // namespace

void GroupAFeatures(const ShogiBoard& board, Color p,
                    FeatureList<kMaxActiveA>* out) {
  out->Clear();
  const int base = KingFrameSq(board, p) * kNumSlots;
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != p;
    for (int tid = 1; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        out->Push(base + BoardSlot(owner, tid, FrameSq(p, sq)));
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      for (int k = 1; k <= cnt; ++k) out->Push(base + HandSlot(owner, h, k));
    }
  }
}

void GroupADiff(const ShogiBoard& board, Color p, FrameState* st,
                FeatureList<128>* adds, FeatureList<128>* subs) {
  adds->Clear();
  subs->Clear();
  const int base = KingFrameSq(board, p) * kNumSlots;
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != p;
    for (int tid = 1; tid < kTypeIds; ++tid) {
      const Bitboard cur = board.pieces(c, TypeFromId(tid));
      const Bitboard old = st->pieces[owner][tid];
      Bitboard diff = cur ^ old;
      if (diff.Empty()) continue;
      Bitboard removed = diff & old;
      Bitboard added = diff & cur;
      while (removed.Any()) {
        const Square sq = removed.Pop();
        subs->Push(base + BoardSlot(owner, tid, FrameSq(p, sq)));
      }
      while (added.Any()) {
        const Square sq = added.Pop();
        adds->Push(base + BoardSlot(owner, tid, FrameSq(p, sq)));
      }
      st->pieces[owner][tid] = cur;
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int nc = hand.Count(HandKindType(h));
      const int oc = st->hand[owner][h];
      for (int k = oc + 1; k <= nc; ++k) adds->Push(base + HandSlot(owner, h, k));
      for (int k = nc + 1; k <= oc; ++k) subs->Push(base + HandSlot(owner, h, k));
      st->hand[owner][h] = static_cast<uint8_t>(nc);
    }
  }
  st->initialized = true;
}

void GroupBFeatures(const ShogiBoard& board, FeatureList<kMaxActiveB>* out) {
  out->Clear();
  const Color stm = board.side_to_move();
  const Bitboard occ = board.occupied();

  for (Color c : {BLACK, WHITE}) {
    const int owner = c != stm;
    // Absolute slots.
    for (int tid = 1; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        out->Push(BoardSlot(owner, tid, FrameSq(stm, sq)));
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      for (int k = 1; k <= cnt; ++k) out->Push(HandSlot(owner, h, k));
    }
    // Threat pairs (attacks on occupied squares, own pieces included).
    for (int tid = 0; tid < kTypeIds; ++tid) {
      const PieceType pt = TypeFromId(tid);
      Bitboard bb = board.pieces(c, pt);
      while (bb.Any()) {
        const Square from = bb.Pop();
        Bitboard att = board.PieceAttacks(pt, c, from, occ) & occ;
        const int own_from = OwnSq(c, from);
        while (att.Any()) {
          const Square to = att.Pop();
          const Piece target = board.piece_on(to);
          const int cls = (target.GetColor() != stm ? 8 : 0) +
                          ThreatClass(TypeId(target.GetType()));
          const int pair = PairIndex(tid, own_from, OwnSq(c, to));
          out->Push(kNumSlots +
                    ((owner * kPairsPerOwner + pair) * kThreatClasses + cls));
        }
      }
    }
  }
  assert(out->n <= kMaxActiveB);
}

Bitboard AttackedSquares(const ShogiBoard& board, Color c) {
  const Bitboard occ = board.occupied();
  Bitboard result = Bitboard::Zero();
  for (int tid = 0; tid < kTypeIds; ++tid) {
    const PieceType pt = TypeFromId(tid);
    Bitboard bb = board.pieces(c, pt);
    while (bb.Any()) {
      const Square from = bb.Pop();
      result |= board.PieceAttacks(pt, c, from, occ);
    }
  }
  return result;
}

// Group B v4 (docs/NNUE_V4_DESIGN.md §1): absolute slots exactly as v1, then
// threat pairs restricted to targets of the opposite colour to the attacker
// (v1 also encoded attacks on one's own pieces). The target owner is therefore
// implied and the class is just the target's type class (8, not 16).
void GroupB4Features(const ShogiBoard& board, FeatureList<kMaxActiveB>* out) {
  out->Clear();
  const Color stm = board.side_to_move();
  const Bitboard occ = board.occupied();

  for (Color c : {BLACK, WHITE}) {
    const int owner = c != stm;
    // Absolute slots (identical to v1).
    for (int tid = 1; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        out->Push(BoardSlot(owner, tid, FrameSq(stm, sq)));
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      for (int k = 1; k <= cnt; ++k) out->Push(HandSlot(owner, h, k));
    }
    // Threat pairs: enemy-occupied targets only.
    const Bitboard enemies = board.pieces(~c);
    for (int tid = 0; tid < kTypeIds; ++tid) {
      const PieceType pt = TypeFromId(tid);
      Bitboard bb = board.pieces(c, pt);
      while (bb.Any()) {
        const Square from = bb.Pop();
        Bitboard att = board.PieceAttacks(pt, c, from, occ) & enemies;
        const int own_from = OwnSq(c, from);
        while (att.Any()) {
          const Square to = att.Pop();
          const int cls = ThreatClass(TypeId(board.piece_on(to).GetType()));
          const int pair = PairIndex(tid, own_from, OwnSq(c, to));
          out->Push(kNumSlots +
                    ((owner * kPairsPerOwner + pair) * kThreatClasses4 + cls));
        }
      }
    }
  }
  assert(out->n <= kMaxActiveB);
}

void PolicyFeatures(const ShogiBoard& board,
                    FeatureList<kMaxActivePolicy>* out) {
  out->Clear();
  const Color stm = board.side_to_move();
  const Bitboard attacked = AttackedSquares(board, ~stm);
  const Bitboard defended = AttackedSquares(board, stm);
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != stm;
    for (int tid = 0; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        const int flags = (attacked.Test(sq) ? 1 : 0) + (defended.Test(sq) ? 2 : 0);
        out->Push((owner * kTypeIds + tid) * 81 + FrameSq(stm, sq) +
                  kBoardSlots * flags);
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      for (int k = 1; k <= cnt; ++k) {
        out->Push(kPolicyBoardInputs + HandSlot(owner, h, k));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Architecture v2 (docs/NNUE_V2_DESIGN.md). Identical slot/owner conventions
// to v1; only the king-square row is replaced by its 3x3 bucket.
// ---------------------------------------------------------------------------

void GroupA2Features(const ShogiBoard& board, Color p,
                     FeatureList<kMaxActiveA>* out) {
  out->Clear();
  const int base = KingBucket(KingFrameSq(board, p)) * kNumSlots;
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != p;
    for (int tid = 1; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        out->Push(base + BoardSlot(owner, tid, FrameSq(p, sq)));
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      for (int k = 1; k <= cnt; ++k) out->Push(base + HandSlot(owner, h, k));
    }
  }
}

void GroupA2Diff(const ShogiBoard& board, Color p, FrameState* st,
                 FeatureList<128>* adds, FeatureList<128>* subs) {
  adds->Clear();
  subs->Clear();
  const int base = KingBucket(KingFrameSq(board, p)) * kNumSlots;
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != p;
    for (int tid = 1; tid < kTypeIds; ++tid) {
      const Bitboard cur = board.pieces(c, TypeFromId(tid));
      const Bitboard old = st->pieces[owner][tid];
      Bitboard diff = cur ^ old;
      if (diff.Empty()) continue;
      Bitboard removed = diff & old;
      Bitboard added = diff & cur;
      while (removed.Any()) {
        const Square sq = removed.Pop();
        subs->Push(base + BoardSlot(owner, tid, FrameSq(p, sq)));
      }
      while (added.Any()) {
        const Square sq = added.Pop();
        adds->Push(base + BoardSlot(owner, tid, FrameSq(p, sq)));
      }
      st->pieces[owner][tid] = cur;
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int nc = hand.Count(HandKindType(h));
      const int oc = st->hand[owner][h];
      for (int k = oc + 1; k <= nc; ++k) adds->Push(base + HandSlot(owner, h, k));
      for (int k = nc + 1; k <= oc; ++k) subs->Push(base + HandSlot(owner, h, k));
      st->hand[owner][h] = static_cast<uint8_t>(nc);
    }
  }
  st->initialized = true;
}

void Policy2Features(const ShogiBoard& board,
                     FeatureList<kMaxActivePolicy2>* out) {
  out->Clear();
  const Color stm = board.side_to_move();
  const int base = KingBucket(KingFrameSq(board, stm)) * kNumSlots;
  const Bitboard attacked = AttackedSquares(board, ~stm);
  const Bitboard defended = AttackedSquares(board, stm);
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != stm;
    for (int tid = 0; tid < kTypeIds; ++tid) {  // kings included (tid 0 live)
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        const int fsq = FrameSq(stm, sq);
        out->Push(base + BoardSlot(owner, tid, fsq));
        const int flags = (attacked.Test(sq) ? 1 : 0) + (defended.Test(sq) ? 2 : 0);
        out->Push(kGroupA2Inputs + (owner * kTypeIds + tid) * 81 + fsq +
                  kBoardSlots * flags);
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      for (int k = 1; k <= cnt; ++k) {
        out->Push(base + HandSlot(owner, h, k));
        out->Push(kGroupA2Inputs + kPolicyBoardInputs + HandSlot(owner, h, k));
      }
    }
  }
}

int PhaseBucket(const ShogiBoard& board) {
  int units = 0;
  for (Color c : {BLACK, WHITE}) {
    for (int tid = 1; tid < kTypeIds; ++tid) {
      units += kPhaseUnits[tid] * board.pieces(c, TypeFromId(tid)).PopCount();
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      units += kPhaseUnits[h + 1] * hand.Count(HandKindType(h));
    }
  }
  // Spec: max units 104 -> phase = min(units * 8 / 105, 7); the min also keeps
  // promotion-heavy positions (units > 104) inside [0, kPhaseBuckets).
  const int phase = units * kPhaseBuckets / 105;
  return phase < kPhaseBuckets ? phase : kPhaseBuckets - 1;
}

// ---------------------------------------------------------------------------
// Architecture v3 (docs/NNUE_V3_DESIGN.md §2). Identical partition to
// YaneuraOu's king3_by_king3_bucket: rank 0 is BLACK's far rank in both.
// ---------------------------------------------------------------------------

int StackBucket(const ShogiBoard& board, int stack_fn) {
  if (stack_fn == kStackFnHand9) {
    int pieces = 0;
    for (Color c : {BLACK, WHITE}) {
      const lczero::Hand hand = board.hand(c);
      for (int h = 0; h < kHandKinds; ++h) pieces += hand.Count(HandKindType(h));
    }
    return pieces / 2 < kStacks - 1 ? pieces / 2 : kStacks - 1;
  }
  const Color stm = board.side_to_move();
  const Square theirs = board.king_square(~stm);
  const int own = KingFrameSq(board, stm) % 9;                      // home rank 8
  const int opp = 8 - (theirs.IsValid() ? FrameSq(stm, theirs) : 0) % 9;  // home rank 8
  return (own / 3) * 3 + opp / 3;
}

}  // namespace jhbr5::nnue
