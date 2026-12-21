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
Bitboard g_below_mask[81];
uint32_t g_feature_set_id = 0;
uint32_t g_value_feature_set_id = 0;
uint32_t g_value_fs4g_feature_set_id = 0;
uint32_t g_value_fs4_feature_set_id = 0;
uint32_t g_value_fs3_feature_set_id = 0;
uint32_t g_policy_feature_set_id = 0;
uint32_t g_bucket_table_id[2] = {0, 0};
bool g_initialized = false;

// Standard Shogi material weights for FS5 material/hand-balance features:
// tid: 0 K, 1 P, 2 L, 3 N, 4 S, 5 B, 6 R, 7 G, 8 +P, 9 +L, 10 +N, 11 +S, 12 +B, 13 +R
constexpr int kBoardMatWeight[kTypeIds] = {0, 1, 3, 4, 5, 8, 10, 6, 6, 6, 6, 6, 11, 13};
// hand kind: 0 P, 1 L, 2 N, 3 S, 4 B, 5 R, 6 G
constexpr int kHandMatWeight[kHandKinds] = {1, 3, 4, 5, 8, 10, 6};

constexpr int kRingDf[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
constexpr int kRingDr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
constexpr int kOuterDf[16] = {-2, -1, 0, 1, 2, -2, 2, -2, 2, -2, 2, -2, -1, 0, 1, 2};
constexpr int kOuterDr[16] = {-2, -2, -2, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 2, 2, 2};

uint32_t Fnv1a(uint32_t h, const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 16777619u;
  }
  return h;
}

uint32_t FnvInt(uint32_t h, int v) { return Fnv1a(h, &v, sizeof(v)); }

inline PieceType HandKindType(int h) {
  return PieceType::FromIdx(static_cast<uint8_t>(h + 1));
}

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
  for (int idx = 0; idx < 81; ++idx) {
    if (idx < lczero::kBBSplit) {
      g_below_mask[idx] = Bitboard::FromRaw((UINT64_C(1) << idx) - 1, 0);
    } else {
      g_below_mask[idx] = Bitboard::FromRaw(
          lczero::kBBMask0, (UINT64_C(1) << (idx - lczero::kBBSplit)) - 1);
    }
  }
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

inline int RingSquareState(const ShogiBoard& board, Color kc, Square rsq,
                           const Bitboard& att_enemy, const Bitboard& att_def) {
  const Piece pc = board.piece_on(rsq);
  if (!pc.IsNone()) {
    if (pc.GetColor() == kc) return att_enemy.Test(rsq) ? 2 : 1;
    return 3;
  }
  return 4 + (att_enemy.Test(rsq) ? 2 : 0) + (att_def.Test(rsq) ? 1 : 0);
}

// FS3 king-ring state using NON-KING defender bitboard `att_def_nk`.
// 0: off-board
// 1..3: own piece (1 safe, 2 attacked+defended_nk, 3 attacked+undefended_nk)
// 4..7: enemy piece (4 undef_by_enemy+nk_cap, 5 undef_by_enemy+king_only,
//                    6 def_by_enemy+nk_cap,   7 def_by_enemy+king_only)
// 8..11: empty (8 + 2*att_enemy + att_def_nk)
inline int RingSquareStateFS3(const ShogiBoard& board, Color kc, Square rsq,
                              const Bitboard& att_enemy,
                              const Bitboard& att_def_nk) {
  const Piece pc = board.piece_on(rsq);
  if (!pc.IsNone()) {
    const bool ae = att_enemy.Test(rsq);
    const bool ad = att_def_nk.Test(rsq);
    if (pc.GetColor() == kc) {
      if (!ae) return 1;
      return ad ? 2 : 3;
    }
    return 4 + (ae ? 2 : 0) + (ad ? 0 : 1);
  }
  return 8 + (att_enemy.Test(rsq) ? 2 : 0) + (att_def_nk.Test(rsq) ? 1 : 0);
}

inline int BestCheckDropState(const Bitboard& chk_sq, const Bitboard& att_enemy,
                              const Bitboard& att_def) {
  if ((chk_sq & att_enemy & ~att_def).Any()) return 3;
  if ((chk_sq & att_enemy & att_def).Any()) return 2;
  if ((chk_sq & ~att_enemy & ~att_def).Any()) return 1;
  return 0;
}

}  // namespace

void Init() {
  if (g_initialized) return;
  InitPairs();
  InitMoveBuckets();

  // Current FS5 ValueNet feature-set id (HalfKA + gated EK + material/hand-vs-king).
  uint32_t h5 = 2166136261u;
  h5 = Fnv1a(h5, "JHBR5-FS5", 9);
  h5 = FnvInt(h5, kKingBuckets);
  h5 = FnvInt(h5, kValueStacks);
  h5 = FnvInt(h5, kNumSlots);
  h5 = FnvInt(h5, kGroupAInputs);
  h5 = FnvInt(h5, kGroupBInputs);
  h5 = FnvInt(h5, kKingZoneInputs);
  h5 = FnvInt(h5, kEnteringKingInputs);
  h5 = FnvInt(h5, kMaterialInputs);
  h5 = FnvInt(h5, kPolicyInputs);
  h5 = FnvInt(h5, kThreatClasses);
  h5 = Fnv1a(h5, g_pairs.off, sizeof(g_pairs.off));
  g_feature_set_id = h5;
  g_value_feature_set_id = h5;

  // Legacy FS4G ValueNet feature-set id (gated EK, HalfKP) so week_g1/week_g2 stay loadable.
  uint32_t h = 2166136261u;
  h = Fnv1a(h, "JHBR5-FS4G", 10);
  h = FnvInt(h, kKingBuckets);
  h = FnvInt(h, kValueStacks);
  h = FnvInt(h, kNumSlots);
  h = FnvInt(h, kGroupAInputs);
  h = FnvInt(h, kGroupBInputsFS4);
  h = FnvInt(h, kKingZoneInputs);
  h = FnvInt(h, kEnteringKingInputs);
  h = FnvInt(h, kPolicyInputs);
  h = FnvInt(h, kThreatClasses);
  h = Fnv1a(h, g_pairs.off, sizeof(g_pairs.off));
  g_value_fs4g_feature_set_id = h;

  // Legacy FS4 (ungated EK) ValueNet feature-set id so existing FS4 v2 nets
  // stay seamlessly loadable alongside FS5, FS4G and FS3 ValueNets.
  uint32_t hv4 = 2166136261u;
  hv4 = Fnv1a(hv4, "JHBR5-FS4", 9);
  hv4 = FnvInt(hv4, kKingBuckets);
  hv4 = FnvInt(hv4, kValueStacks);
  hv4 = FnvInt(hv4, kNumSlots);
  hv4 = FnvInt(hv4, kGroupAInputs);
  hv4 = FnvInt(hv4, kGroupBInputsFS4);
  hv4 = FnvInt(hv4, kKingZoneInputs);
  hv4 = FnvInt(hv4, kEnteringKingInputs);
  hv4 = FnvInt(hv4, kPolicyInputs);
  hv4 = FnvInt(hv4, kThreatClasses);
  hv4 = Fnv1a(hv4, g_pairs.off, sizeof(g_pairs.off));
  g_value_fs4_feature_set_id = hv4;

  // FS3-V1 ValueNet feature-set id (266,772 Group B inputs, trained when
  // kPolicyInputs was 10819) so existing FS3 ValueNets (e.g. FS3-W v3) stay
  // seamlessly loadable alongside FS4 ValueNets and Policy FS3/MB3.
  uint32_t hv3 = 2166136261u;
  constexpr int kFs2PolicyInputs = 10819;
  hv3 = Fnv1a(hv3, "JHBR5-FS3", 9);
  hv3 = FnvInt(hv3, kKingBuckets);
  hv3 = FnvInt(hv3, kValueStacks);
  hv3 = FnvInt(hv3, kNumSlots);
  hv3 = FnvInt(hv3, kGroupAInputs);
  hv3 = FnvInt(hv3, kGroupBInputsFS3);
  hv3 = FnvInt(hv3, kKingZoneInputs);
  hv3 = FnvInt(hv3, kFs2PolicyInputs);
  hv3 = FnvInt(hv3, kThreatClasses);
  hv3 = Fnv1a(hv3, g_pairs.off, sizeof(g_pairs.off));
  g_value_fs3_feature_set_id = hv3;

  // FS3 PolicyNet feature-set id (kPolicyInputs = 11441) so existing Policy
  // FS3/MB3 nets stay seamlessly loadable without re-exporting.
  uint32_t hp = 2166136261u;
  hp = Fnv1a(hp, "JHBR5-FS3", 9);
  hp = FnvInt(hp, kKingBuckets);
  hp = FnvInt(hp, kValueStacks);
  hp = FnvInt(hp, kNumSlots);
  hp = FnvInt(hp, kGroupAInputs);
  hp = FnvInt(hp, kGroupBInputsFS3);
  hp = FnvInt(hp, kKingZoneInputs);
  hp = FnvInt(hp, kPolicyInputs);
  hp = FnvInt(hp, kThreatClasses);
  hp = Fnv1a(hp, g_pairs.off, sizeof(g_pairs.off));
  g_policy_feature_set_id = hp;

  for (int see = 0; see < 2; ++see) {
    uint32_t b = 2166136261u;
    b = Fnv1a(b, "JHBR5-MB3", 9);
    b = FnvInt(b, kBaseBuckets);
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

uint32_t ValueFeatureSetId() {
  assert(g_initialized);
  return g_value_feature_set_id;
}

uint32_t ValueFeatureSetIdFS4G() {
  assert(g_initialized);
  return g_value_fs4g_feature_set_id;
}

uint32_t ValueFeatureSetIdFS4() {
  assert(g_initialized);
  return g_value_fs4_feature_set_id;
}

uint32_t ValueFeatureSetIdFS3() {
  assert(g_initialized);
  return g_value_fs3_feature_set_id;
}

uint32_t PolicyFeatureSetId() {
  assert(g_initialized);
  return g_policy_feature_set_id;
}

uint32_t BucketTableId(bool see_doubling) {
  assert(g_initialized);
  return g_bucket_table_id[see_doubling ? 1 : 0];
}

const PairTables& Pairs() { return g_pairs; }

Bitboard BelowMask(int idx) {
  assert(idx >= 0 && idx < 81);
  return g_below_mask[idx];
}

int PairIndex(int tid, int own_from, int own_to) {
  const Bitboard& dest = g_pairs.dest[tid][own_from];
  assert(dest.Test(Square::FromIdx(static_cast<uint8_t>(own_to))));
  return g_pairs.off[tid][own_from] + (dest & g_below_mask[own_to]).PopCount();
}

int KingFrameSq(const ShogiBoard& board, Color p) {
  // Positions without a king (tsume problems, tests) use square 0 so that the
  // mapping stays total; real games always have both kings.
  const Square k = board.king_square(p);
  return k.IsValid() ? FrameSq(p, k) : 0;
}

int ValueBucket(const ShogiBoard& board) {
  int hand_cnt = 0;
  for (Color c : {BLACK, WHITE}) {
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      hand_cnt += hand.Count(HandKindType(h));
    }
  }
  const int promo_cnt =
      (board.pieces(lczero::kProPawn) | board.pieces(lczero::kProLance) |
       board.pieces(lczero::kProKnight) | board.pieces(lczero::kProSilver) |
       board.pieces(lczero::kHorse) | board.pieces(lczero::kDragon))
          .PopCount();
  const int raw = hand_cnt + 2 * promo_cnt;
  if (raw == 0) return 0;
  if (raw <= 2) return 1;
  if (raw <= 4) return 2;
  if (raw <= 7) return 3;
  if (raw <= 10) return 4;
  if (raw <= 14) return 5;
  if (raw <= 19) return 6;
  return 7;
}

void GroupAFeatures(const ShogiBoard& board, Color p,
                    FeatureList<kMaxActiveA>* out, bool include_opp_king) {
  out->Clear();
  bool mirror = false;
  const int base = KingBucket(board, p, &mirror) * kNumSlots;
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != p;
    const int tid_start = (include_opp_king && owner == 1) ? 0 : 1;
    for (int tid = tid_start; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        out->Push(base + BoardSlot(owner, tid, FrameSqM(p, sq, mirror)));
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
                FeatureList<128>* adds, FeatureList<128>* subs,
                bool include_opp_king) {
  adds->Clear();
  subs->Clear();
  bool mirror = false;
  const int base = KingBucket(board, p, &mirror) * kNumSlots;
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != p;
    const int tid_start = (include_opp_king && owner == 1) ? 0 : 1;
    for (int tid = tid_start; tid < kTypeIds; ++tid) {
      const Bitboard cur = board.pieces(c, TypeFromId(tid));
      const Bitboard old = st->pieces[owner][tid];
      Bitboard diff = cur ^ old;
      if (diff.Empty()) continue;
      Bitboard removed = diff & old;
      Bitboard added = diff & cur;
      while (removed.Any()) {
        const Square sq = removed.Pop();
        subs->Push(base + BoardSlot(owner, tid, FrameSqM(p, sq, mirror)));
      }
      while (added.Any()) {
        const Square sq = added.Pop();
        adds->Push(base + BoardSlot(owner, tid, FrameSqM(p, sq, mirror)));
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
  st->mirrored = mirror;
  st->initialized = true;
}

int GroupBFeatures(const ShogiBoard& board, FeatureList<kMaxActiveB>* out,
                   EkMode ek_mode) {
  out->Clear();
  const Color stm = board.side_to_move();
  const Bitboard occ = board.occupied();
  const bool half_ka = HasHalfKA(ek_mode);

  // 1. Absolute board + hand slots (all indices < kNumSlots). Emitted first so
  //    ValueScratch can evaluate the clamped PST skip over [0, n_slots).
  //    In FS5 (HalfKA), tid=0 (both kings) is included and material/hand totals
  //    are accumulated in the same pass.
  int mat_total[2] = {0, 0};
  int hand_mat[2] = {0, 0};
  const int tid_start = half_ka ? 0 : 1;
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != stm;
    for (int tid = tid_start; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      const int w = kBoardMatWeight[tid];
      while (bb.Any()) {
        const Square sq = bb.Pop();
        out->Push(BoardSlot(owner, tid, FrameSq(stm, sq)));
        mat_total[owner] += w;
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      if (cnt > 0) {
        const int hm = cnt * kHandMatWeight[h];
        mat_total[owner] += hm;
        hand_mat[owner] += hm;
        for (int k = 1; k <= cnt; ++k) out->Push(HandSlot(owner, h, k));
      }
    }
  }
  const int n_slots = out->n;

  // Precompute 3x3 ring bitboards and direction maps for both kings so we can
  // accumulate exact attacker and non-king defender counts inside the piece loop.
  const Color king_color[2] = {stm, ~stm};
  Square king_sq[2] = {board.king_square(king_color[0]),
                       board.king_square(king_color[1])};
  Bitboard ring_bb[2] = {Bitboard::Zero(), Bitboard::Zero()};
  int8_t ring_dir[2][81];
  Square ring_sq[2][8];
  bool ring_valid[2][8] = {};
  for (int ko = 0; ko < 2; ++ko) {
    for (int s = 0; s < 81; ++s) ring_dir[ko][s] = -1;
    if (!king_sq[ko].IsValid()) continue;
    const Color kc = king_color[ko];
    const int own_k = OwnSq(kc, king_sq[ko]);
    const int kf = own_k / 9;
    const int kr = own_k % 9;
    for (int d = 0; d < 8; ++d) {
      const int nf = kf + kRingDf[d];
      const int nr = kr + kRingDr[d];
      if (nf >= 0 && nf < 9 && nr >= 0 && nr < 9) {
        const int fsq = nf * 9 + nr;
        const Square rsq = Square::FromIdx(
            static_cast<uint8_t>(kc == BLACK ? fsq : 80 - fsq));
        ring_valid[ko][d] = true;
        ring_sq[ko][d] = rsq;
        ring_bb[ko].Set(rsq);
        ring_dir[ko][rsq.as_idx()] = static_cast<int8_t>(d);
      }
    }
  }

  // 2. Threat pairs (attacks on occupied squares, own pieces included), while
  //    accumulating full + non-king attack bitboards and exact king-ring counts.
  Bitboard attacked_by[2] = {Bitboard::Zero(), Bitboard::Zero()};
  Bitboard attacked_by_nk[2] = {Bitboard::Zero(), Bitboard::Zero()};
  uint8_t atk_cnt[2][8] = {};
  uint8_t def_cnt[2][8] = {};
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != stm;
    Bitboard att_union = Bitboard::Zero();
    Bitboard att_nk = Bitboard::Zero();
    for (int tid = 0; tid < kTypeIds; ++tid) {
      const PieceType pt = TypeFromId(tid);
      Bitboard bb = board.pieces(c, pt);
      while (bb.Any()) {
        const Square from = bb.Pop();
        const Bitboard full_att = board.PieceAttacks(pt, c, from, occ);
        att_union |= full_att;
        if (tid != 0) att_nk |= full_att;
        for (int ko = 0; ko < 2; ++ko) {
          Bitboard hit = full_att & ring_bb[ko];
          if (hit.Empty()) continue;
          const bool is_def = (c == king_color[ko]);
          if (is_def && tid == 0) continue;
          while (hit.Any()) {
            const int d = ring_dir[ko][hit.Pop().as_idx()];
            if (is_def) {
              ++def_cnt[ko][d];
            } else {
              ++atk_cnt[ko][d];
            }
          }
        }
        Bitboard att = full_att & occ;
        if (att.Empty()) continue;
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
    attacked_by[c] = att_union;
    attacked_by_nk[c] = att_nk;
  }

  // 3. Shogi king-zone, attack-map, and drop-threat features (JHBR5-FS3).
  constexpr int kOffRing = 0;                                                // 192
  constexpr int kOffCount = kOffRing + kKingZoneRingInputs;                  // 192 (+256)
  constexpr int kOffSurplus = kOffCount + kKingZoneCountInputs;              // 448 (+24)
  constexpr int kOffEscape = kOffSurplus + kKingZoneSurplusInputs;           // 472 (+18)
  constexpr int kOffCheck = kOffEscape + kKingZoneEscapeInputs;              // 490 (+4)
  constexpr int kOffCheckerProf = kOffCheck + kKingZoneCheckInputs;          // 494 (+224)
  constexpr int kOffDropRing = kOffCheckerProf + kKingZoneCheckerProfInputs; // 718 (+224)
  constexpr int kOffCheckDrop = kOffDropRing + kKingZoneDropRingInputs;      // 942 (+56)
  constexpr int kOffOuterRing = kOffCheckDrop + kKingZoneCheckDropInputs;    // 998 (+96)
  constexpr int kOffOpenRay = kOffOuterRing + kKingZoneOuterRingInputs;      // 1094 (+32)
  constexpr int kOffPinned = kOffOpenRay + kKingZoneOpenRayInputs;           // 1126 (+6)
  static_assert(kOffPinned + kKingZonePinnedInputs == kKingZoneInputs);

  const Bitboard empty_bb = ~occ;
  int king_surplus[2] = {0, 0};
  for (int ko = 0; ko < 2; ++ko) {
    const Color kc = king_color[ko];
    const Color atk = ~kc;
    const Square ksq = king_sq[ko];
    if (!ksq.IsValid()) continue;

    const Bitboard& att_enemy = attacked_by[atk];
    const Bitboard& att_def_nk = attacked_by_nk[kc];
    const Bitboard def_pieces = board.pieces(kc);
    const lczero::Hand atk_hand = board.hand(atk);

    uint8_t has_hand[kHandKinds];
    bool any_hand = false;
    for (int h = 0; h < kHandKinds; ++h) {
      has_hand[h] = atk_hand.Count(HandKindType(h)) > 0 ? 1 : 0;
      any_hand |= (has_hand[h] != 0);
    }

    const int own_k = OwnSq(kc, ksq);
    const int kf = own_k / 9;
    const int kr = own_k % 9;
    int escape_cnt = 0;
    int surplus = 0;

    // 3a. 3x3 ring states (non-king defended), (atk_cnt x def_cnt), surplus, drop-ring.
    for (int d = 0; d < 8; ++d) {
      int state = 0;
      if (ring_valid[ko][d]) {
        const Square rsq = ring_sq[ko][d];
        state = RingSquareStateFS3(board, kc, rsq, att_enemy, att_def_nk);
        if (!def_pieces.Test(rsq) && !att_enemy.Test(rsq)) ++escape_cnt;
        const int ac = std::min<int>(atk_cnt[ko][d], 3);
        const int dc = std::min<int>(def_cnt[ko][d], 3);
        out->Push(kKingZoneOff + kOffCount + ((ko * 8 + d) * 16 + ac * 4 + dc));
        if (atk_cnt[ko][d] > def_cnt[ko][d]) {
          surplus += static_cast<int>(atk_cnt[ko][d] - def_cnt[ko][d]);
        }
        if (any_hand && state >= 10) {
          // Empty ring square attacked by enemy (state 10 = undefended by non-king, 11 = defended).
          const int undef = (state == 10) ? 1 : 0;
          for (int h = 0; h < kHandKinds; ++h) {
            if (has_hand[h]) {
              out->Push(kKingZoneOff + kOffDropRing +
                        (((ko * kHandKinds + h) * 8 + d) * 2 + undef));
            }
          }
        }
      }
      out->Push(kKingZoneOff + kOffRing + (ko * 8 + d) * kKingRingStates + state);
    }
    king_surplus[ko] = surplus;
    out->Push(kKingZoneOff + kOffSurplus + ko * 12 + std::min(surplus, 11));
    out->Push(kKingZoneOff + kOffEscape + ko * 9 + escape_cnt);

    // 3b. Check count & detailed checking-piece profile (deduplicated).
    Bitboard checkers = board.AttackersTo(ksq, occ, atk);
    if (checkers.Any()) {
      out->Push(kKingZoneOff + kOffCheck + ko * 2 + (checkers.MoreThanOne() ? 1 : 0));
      int emitted[4];
      int n_emitted = 0;
      while (checkers.Any()) {
        const Square csq = checkers.Pop();
        const int ctid = TypeId(board.piece_on(csq).GetType());
        const int adj = ring_bb[ko].Test(csq) ? 1 : 0;
        const int enemy_def = att_enemy.Test(csq) ? 1 : 0;
        const int nk_cap = att_def_nk.Test(csq) ? 1 : 0;
        const int idx = kKingZoneOff + kOffCheckerProf +
                        ((ko * kTypeIds + ctid) * 8 + adj * 4 + enemy_def * 2 + nk_cap);
        bool dup = false;
        for (int e = 0; e < n_emitted; ++e) {
          if (emitted[e] == idx) {
            dup = true;
            break;
          }
        }
        if (!dup) {
          if (n_emitted < 4) emitted[n_emitted++] = idx;
          out->Push(idx);
        }
      }
    }

    // 3c. Checking-drop availability (using non-king defender map).
    if (any_hand) {
      for (int h = 0; h < kHandKinds; ++h) {
        if (!has_hand[h]) continue;
        const Bitboard chk_sq = board.PieceAttacks(HandKindType(h), kc, ksq, occ) & empty_bb;
        if (chk_sq.Any()) {
          const int best = BestCheckDropState(chk_sq, att_enemy, att_def_nk);
          out->Push(kKingZoneOff + kOffCheckDrop + (ko * kHandKinds + h) * 4 + best);
        }
      }
    }

    // 3d. 5x5 outer-ring (Chebyshev distance 2) tactical pressure.
    for (int o = 0; o < 16; ++o) {
      const int nf = kf + kOuterDf[o];
      const int nr = kr + kOuterDr[o];
      if (nf < 0 || nf >= 9 || nr < 0 || nr >= 9) continue;
      const int fsq = nf * 9 + nr;
      const Square osq = Square::FromIdx(
          static_cast<uint8_t>(kc == BLACK ? fsq : 80 - fsq));
      const Piece pc = board.piece_on(osq);
      if (!pc.IsNone()) {
        if (pc.GetColor() == atk) {
          out->Push(kKingZoneOff + kOffOuterRing + (ko * 16 + o) * 3 + 0);
        } else if (att_enemy.Test(osq)) {
          out->Push(kKingZoneOff + kOffOuterRing + (ko * 16 + o) * 3 + 2);
        }
      } else if (att_enemy.Test(osq)) {
        out->Push(kKingZoneOff + kOffOuterRing + (ko * 16 + o) * 3 + 1);
      }
    }

    // 3e. Open rook/bishop slider corridors to king & pinned own defenders.
    const int rook_open = std::min(
        (RookEffect(ksq, occ) & empty_bb).PopCount(), 7);
    const int bishop_open = std::min(
        (BishopEffect(ksq, occ) & empty_bb).PopCount(), 7);
    out->Push(kKingZoneOff + kOffOpenRay + (ko * 2 + 0) * 8 + rook_open);
    out->Push(kKingZoneOff + kOffOpenRay + (ko * 2 + 1) * 8 + bishop_open);

    const int pinned_cnt = std::min(
        (board.ComputeBlockersForKing(kc) & def_pieces).PopCount(), 2);
    out->Push(kKingZoneOff + kOffPinned + ko * 3 + pinned_cnt);
  }

  // 4. Rule-agnostic entering-king features (JHBR5-FS4G / FS4).
  //    Encodes raw camp pieces (1..12) and raw points (10..34) so both
  //    CSARule27 (28/27) and CSARule24 (24 draw / 31 win) are fully resolved.
  //    In FS4G (kFs4Gated), only emitted when the king is on ranks 1..4
  //    (in or adjacent to the enemy camp) to prevent noise in normal endgames.
  if (ek_mode != EkMode::kNone) {
    const Color ek_color[2] = {stm, ~stm};
    for (int ko = 0; ko < 2; ++ko) {
      const Color kc = ek_color[ko];
      const int base = kEnteringKingOff + ko * kEnteringKingPerSide;
      const Square ksq = board.king_square(kc);
      if (!ksq.IsValid()) continue;
      const int k_rank = FrameSq(kc, ksq) % 9;
      if ((ek_mode == EkMode::kFs4Gated || ek_mode == EkMode::kFs5) && k_rank > 3) continue;
      const auto ek = board.ComputeEnteringKingInfo(kc);
      if (ek.king_in_camp) {
        out->Push(base + 0);
      } else if (k_rank == 3) {
        out->Push(base + 1);
      }
      const int pcs = std::min(ek.pieces_in_camp, 12);
      for (int k = 0; k < pcs; ++k) {
        out->Push(base + 2 + k);
      }
      const int pts_hi = std::min(ek.points, 34);
      for (int p = 10; p <= pts_hi; ++p) {
        out->Push(base + 14 + (p - 10));
      }
      if (ek.king_in_camp) {
        if (ek.pieces_in_camp >= 10) out->Push(base + 39);
        if (ek.points >= 24) out->Push(base + 40);
        if (ek.points >= 27) out->Push(base + 41);
        if (ek.points >= 28) out->Push(base + 42);
        if (ek.points >= 31) out->Push(base + 43);
      }
    }
  }

  // 5. Material-balance, hand-power & material-vs-king-pressure features (JHBR5-FS5).
  if (HasMaterialFeatures(ek_mode)) {
    const int mat_diff = mat_total[0] - mat_total[1];
    const int hand_diff = hand_mat[0] - hand_mat[1];
    const int net_mat_bin = std::clamp(mat_diff, -20, 20) + 20;
    const int net_hand_bin = std::clamp(hand_diff, -16, 16) + 16;
    const int h_us_bin = std::min(hand_mat[0], 20);
    const int h_them_bin = std::min(hand_mat[1], 20);
    out->Push(kMaterialOff + 0 + net_mat_bin);
    out->Push(kMaterialOff + 41 + net_hand_bin);
    out->Push(kMaterialOff + 74 + h_us_bin);
    out->Push(kMaterialOff + 95 + h_them_bin);
    const int mat_tier = (mat_diff <= -4) ? 0 : ((mat_diff >= 4) ? 2 : 1);
    for (int ko = 0; ko < 2; ++ko) {
      if (!king_sq[ko].IsValid()) continue;
      const int s_tier = std::min(king_surplus[ko], 3);
      out->Push(kMaterialOff + 116 + ko * 12 + mat_tier * 4 + s_tier);
    }
  }

  assert(out->n <= kMaxActiveB);
  return n_slots;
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

void PolicyFeatures(const ShogiBoard& board,
                    FeatureList<kMaxActivePolicy>* out) {
  out->Clear();
  const Color stm = board.side_to_move();
  const bool mirror = PolicyMirror(board);
  const Bitboard occ = board.occupied();
  const Bitboard empty_bb = ~occ;

  const Square own_ksq = board.king_square(stm);
  const Square opp_ksq = board.king_square(~stm);
  const int own_km = own_ksq.IsValid() ? FrameSqM(stm, own_ksq, mirror) : -1;
  const int opp_km = opp_ksq.IsValid() ? FrameSqM(stm, opp_ksq, mirror) : -1;
  const int own_kf = own_km >= 0 ? own_km / 9 : -10;
  const int own_kr = own_km >= 0 ? own_km % 9 : -10;
  const int opp_kf = opp_km >= 0 ? opp_km / 9 : -10;
  const int opp_kr = opp_km >= 0 ? opp_km % 9 : -10;

  // Precompute mirrored 3x3 ring maps for both kings so we collect full +
  // non-king attack maps and exact ring counts in one single pass over pieces.
  const Color king_color[2] = {stm, ~stm};
  const Square king_sq[2] = {own_ksq, opp_ksq};
  const int king_km[2] = {own_km, opp_km};
  Bitboard ring_bb[2] = {Bitboard::Zero(), Bitboard::Zero()};
  int8_t ring_dir[2][81];
  Square ring_sq[2][8];
  bool ring_valid[2][8] = {};
  for (int ko = 0; ko < 2; ++ko) {
    for (int s = 0; s < 81; ++s) ring_dir[ko][s] = -1;
    if (!king_sq[ko].IsValid()) continue;
    const int kf = king_km[ko] / 9;
    const int kr = king_km[ko] % 9;
    const int dr_sign = (ko == 0) ? 1 : -1;
    for (int d = 0; d < 8; ++d) {
      const int nf = kf + kRingDf[d];
      const int nr = kr + kRingDr[d] * dr_sign;
      if (nf >= 0 && nf < 9 && nr >= 0 && nr < 9) {
        const int mf = nf * 9 + nr;
        const int fsq = mirror ? MirrorSq(mf) : mf;
        const Square rsq = Square::FromIdx(
            static_cast<uint8_t>(stm == BLACK ? fsq : 80 - fsq));
        ring_valid[ko][d] = true;
        ring_sq[ko][d] = rsq;
        ring_bb[ko].Set(rsq);
        ring_dir[ko][rsq.as_idx()] = static_cast<int8_t>(d);
      }
    }
  }

  Bitboard att_full[2] = {Bitboard::Zero(), Bitboard::Zero()};
  Bitboard att_nk[2] = {Bitboard::Zero(), Bitboard::Zero()};
  uint8_t atk_cnt[2][8] = {};
  uint8_t def_cnt[2][8] = {};
  for (Color c : {BLACK, WHITE}) {
    Bitboard u = Bitboard::Zero();
    Bitboard unk = Bitboard::Zero();
    for (int tid = 0; tid < kTypeIds; ++tid) {
      const PieceType pt = TypeFromId(tid);
      Bitboard bb = board.pieces(c, pt);
      while (bb.Any()) {
        const Square from = bb.Pop();
        const Bitboard fa = board.PieceAttacks(pt, c, from, occ);
        u |= fa;
        if (tid != 0) unk |= fa;
        for (int ko = 0; ko < 2; ++ko) {
          Bitboard hit = fa & ring_bb[ko];
          if (hit.Empty()) continue;
          const bool is_def = (c == king_color[ko]);
          if (is_def && tid == 0) continue;
          while (hit.Any()) {
            const int d = ring_dir[ko][hit.Pop().as_idx()];
            if (is_def) {
              ++def_cnt[ko][d];
            } else {
              ++atk_cnt[ko][d];
            }
          }
        }
      }
    }
    att_full[c] = u;
    att_nk[c] = unk;
  }
  const Bitboard& attacked = att_full[~stm];
  const Bitboard& defended = att_full[stm];

  // 1. Mirrored board piece-square x attack/defense + 5x5 local king contexts.
  for (Color c : {BLACK, WHITE}) {
    const int owner = c != stm;
    for (int tid = 0; tid < kTypeIds; ++tid) {
      Bitboard bb = board.pieces(c, TypeFromId(tid));
      while (bb.Any()) {
        const Square sq = bb.Pop();
        const int msq = FrameSqM(stm, sq, mirror);
        const int flags = (attacked.Test(sq) ? 1 : 0) + (defended.Test(sq) ? 2 : 0);
        out->Push((owner * kTypeIds + tid) * 81 + msq + kBoardSlots * flags);

        const int sf = msq / 9;
        const int sr = msq % 9;
        if (own_km >= 0 && sq != own_ksq) {
          const int df = sf - own_kf;
          const int dr = sr - own_kr;
          if (df >= -2 && df <= 2 && dr >= -2 && dr <= 2) {
            out->Push(kPolicyOwnKingLocalOff +
                      (owner * kTypeIds + tid) * 25 + (df + 2) * 5 + (dr + 2));
          }
        }
        if (opp_km >= 0 && sq != opp_ksq) {
          const int df = sf - opp_kf;
          const int dr = sr - opp_kr;
          if (df >= -2 && df <= 2 && dr >= -2 && dr <= 2) {
            out->Push(kPolicyOppKingLocalOff +
                      (owner * kTypeIds + tid) * 25 + (df + 2) * 5 + (dr + 2));
          }
        }
      }
    }
    const lczero::Hand hand = board.hand(c);
    for (int h = 0; h < kHandKinds; ++h) {
      const int cnt = hand.Count(HandKindType(h));
      for (int k = 1; k <= cnt; ++k) {
        out->Push(kPolicyHandOff + HandSlot(owner, h, k));
      }
    }
  }

  // 2. Own check count + checker type x adjacent/slider.
  if (own_ksq.IsValid()) {
    Bitboard checkers = board.AttackersTo(own_ksq, occ, ~stm);
    const int chk_cnt = checkers.Empty() ? 0 : (checkers.MoreThanOne() ? 2 : 1);
    out->Push(kPolicyCheckOff + chk_cnt);
    uint32_t seen_chk = 0;
    const Bitboard own_ring = lczero::ShogiTables::KingEffectBB[own_ksq.as_idx()];
    while (checkers.Any()) {
      const Square csq = checkers.Pop();
      const int ctid = TypeId(board.piece_on(csq).GetType());
      const int is_far = own_ring.Test(csq) ? 0 : 1;
      const int code = ctid * 2 + is_far;
      if (!(seen_chk & (1u << code))) {
        seen_chk |= (1u << code);
        out->Push(kPolicyCheckOff + 3 + code);
      }
    }
  } else {
    out->Push(kPolicyCheckOff + 0);
  }

  // 3. FS3 king-attack context for both kings (non-king defended, mirrored stm frame).
  for (int ko = 0; ko < 2; ++ko) {
    const Color kc = king_color[ko];
    const Color atk = ~kc;
    const Square ksq = king_sq[ko];
    if (!ksq.IsValid()) continue;

    const Bitboard& att_enemy = att_full[atk];
    const Bitboard& att_def_nk = att_nk[kc];
    const lczero::Hand atk_hand = board.hand(atk);
    uint8_t has_hand[kHandKinds];
    bool any_hand = false;
    for (int h = 0; h < kHandKinds; ++h) {
      has_hand[h] = atk_hand.Count(HandKindType(h)) > 0 ? 1 : 0;
      any_hand |= (has_hand[h] != 0);
    }

    const int kf = king_km[ko] / 9;
    const int kr = king_km[ko] % 9;
    const int dr_sign = (ko == 0) ? 1 : -1;

    for (int d = 0; d < 8; ++d) {
      int state = 0;
      if (ring_valid[ko][d]) {
        const Square rsq = ring_sq[ko][d];
        state = RingSquareStateFS3(board, kc, rsq, att_enemy, att_def_nk);
        const int ac = std::min<int>(atk_cnt[ko][d], 3);
        const int dc = std::min<int>(def_cnt[ko][d], 3);
        out->Push(kPolicyCountOff + ((ko * 8 + d) * 16 + ac * 4 + dc));
        if (any_hand && state >= 10) {
          const int undef = (state == 10) ? 1 : 0;
          for (int h = 0; h < kHandKinds; ++h) {
            if (has_hand[h]) {
              out->Push(kPolicyDropRingOff +
                        (((ko * kHandKinds + h) * 8 + d) * 2 + undef));
            }
          }
        }
      }
      out->Push(kPolicyRingOff + (ko * 8 + d) * kKingRingStates + state);
    }

    if (any_hand) {
      for (int h = 0; h < kHandKinds; ++h) {
        if (!has_hand[h]) continue;
        const Bitboard chk_sq = board.PieceAttacks(HandKindType(h), kc, ksq, occ) & empty_bb;
        if (chk_sq.Any()) {
          const int best = BestCheckDropState(chk_sq, att_enemy, att_def_nk);
          out->Push(kPolicyCheckDropOff + (ko * kHandKinds + h) * 4 + best);
        }
      }
    }

    for (int o = 0; o < 16; ++o) {
      const int nf = kf + kOuterDf[o];
      const int nr = kr + kOuterDr[o] * dr_sign;
      if (nf < 0 || nf >= 9 || nr < 0 || nr >= 9) continue;
      const int mf = nf * 9 + nr;
      const int fsq = mirror ? MirrorSq(mf) : mf;
      const Square osq = Square::FromIdx(
          static_cast<uint8_t>(stm == BLACK ? fsq : 80 - fsq));
      const Piece pc = board.piece_on(osq);
      if (!pc.IsNone()) {
        if (pc.GetColor() == atk) {
          out->Push(kPolicyOuterRingOff + (ko * 16 + o) * 3 + 0);
        } else if (att_enemy.Test(osq)) {
          out->Push(kPolicyOuterRingOff + (ko * 16 + o) * 3 + 2);
        }
      } else if (att_enemy.Test(osq)) {
        out->Push(kPolicyOuterRingOff + (ko * 16 + o) * 3 + 1);
      }
    }

    const int rook_open = std::min(
        (RookEffect(ksq, occ) & empty_bb).PopCount(), 7);
    const int bishop_open = std::min(
        (BishopEffect(ksq, occ) & empty_bb).PopCount(), 7);
    out->Push(kPolicyOpenRayOff + (ko * 2 + 0) * 8 + rook_open);
    out->Push(kPolicyOpenRayOff + (ko * 2 + 1) * 8 + bishop_open);

    const int pinned_cnt = std::min(
        (board.ComputeBlockersForKing(kc) & board.pieces(kc)).PopCount(), 2);
    out->Push(kPolicyPinnedOff + ko * 3 + pinned_cnt);
  }

  assert(out->n <= kMaxActivePolicy);
}

}  // namespace jhbr5::nnue
