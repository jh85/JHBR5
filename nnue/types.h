// JHBR5 NNUE — shared constants and small types.
//
// Everything that defines the *meaning* of a feature index or a move bucket
// lives here and in features.cc / move_buckets.cc. The Python trainer must
// never re-implement any of it; it calls this code through pybind11.
//
// See docs/DESIGN.md sections 3–4 for the rationale.

#pragma once

#include <cstdint>

#include "shogi/types.h"

namespace jhbr5::nnue {

using lczero::BLACK;
using lczero::Color;
using lczero::PieceType;
using lczero::Square;
using lczero::WHITE;

// ---------------------------------------------------------------------------
// Piece type ids used by every table: 0 = king, 1..7 = JHBR3 PieceType idx
// (P L N S B R G), 8..13 = promoted (+P +L +N +S +B +R, JHBR3 idx 9..14 - 1).
// ---------------------------------------------------------------------------
constexpr int kTypeIds = 14;

constexpr int TypeId(PieceType pt) {
  return pt.idx == 8 ? 0 : (pt.idx < 8 ? pt.idx : pt.idx - 1);
}

constexpr PieceType TypeFromId(int tid) {
  return PieceType::FromIdx(static_cast<uint8_t>(
      tid == 0 ? 8 : (tid < 8 ? tid : tid + 1)));
}

// Hand piece kinds are indexed by JHBR3 PieceType idx - 1: 0 P, 1 L, 2 N,
// 3 S, 4 B, 5 R, 6 G.
constexpr int kHandKinds = 7;
constexpr int kHandMax[kHandKinds] = {18, 4, 4, 4, 2, 2, 4};
constexpr int kHandOff[kHandKinds] = {0, 18, 22, 26, 30, 32, 34};
constexpr int kHandSlotsPerOwner = 38;

// ---------------------------------------------------------------------------
// Piece slots ("BonaPiece"): every non-king piece occupies exactly one slot in
// a frame. Hands use thermometer encoding (k pieces -> slots 1..k).
// ---------------------------------------------------------------------------
constexpr int kHandSlots = 2 * kHandSlotsPerOwner;              // 76
constexpr int kBoardSlots = 2 * kTypeIds * 81;                  // 2268
constexpr int kNumSlots = kHandSlots + kBoardSlots;             // 2344

// owner: 0 = the frame's side, 1 = its opponent. sq is already in the frame.
constexpr int BoardSlot(int owner, int tid, int frame_sq) {
  return kHandSlots + (owner * kTypeIds + tid) * 81 + frame_sq;
}
constexpr int HandSlot(int owner, int hand_kind, int count_index /*1-based*/) {
  return owner * kHandSlotsPerOwner + kHandOff[hand_kind] + count_index - 1;
}

// ---------------------------------------------------------------------------
// Value net input groups.
// ---------------------------------------------------------------------------
// Horizontal mirroring: king files 5..8 mirror to 3..0 (45 canonical king squares).
constexpr int kKingBuckets = 45;

// Group A: horizontally-mirrored king-relative slots, one table shared by both frames.
constexpr int kGroupAInputs = kKingBuckets * kNumSlots;         // 105,480
constexpr int kMaxActiveA = 128;   // 38 in legal positions; test/tsume sfens may exceed

// Training-only virtual feature for group A (docs/DESIGN.md §9.3): board
// slot type/owner x king-relative offset (17x17); hand slots map to a zero
// padding row. Folded into the group-A table at export; the engine never
// uses it, but the index lives here so the trainer has no mapping code.
constexpr int kKPrelOffsets = 17 * 17;
constexpr int kKPrelInputs = 2 * kTypeIds * kKPrelOffsets + 1;   // 8093, last = padding
constexpr int KPrelIndex(int group_a_index) {
  const int k = group_a_index / kNumSlots;
  const int slot = group_a_index % kNumSlots;
  if (slot < kHandSlots) return kKPrelInputs - 1;
  const int b = slot - kHandSlots;
  const int owner_tid = b / 81;   // owner * kTypeIds + tid
  const int sq = b % 81;
  const int dx = sq / 9 - k / 9 + 8;
  const int dy = sq % 9 - k % 9 + 8;
  return owner_tid * kKPrelOffsets + dx * 17 + dy;
}

// Group B: absolute slots (stm frame) + attacker->target threat pairs +
// Shogi king-zone / attack-map / drop-threat features (JHBR5-FS3).
constexpr int kPairsPerOwner = 8228;    // verified at Init()
constexpr int kThreatClasses = 16;      // target owner (2) x type class (8)
constexpr int kThreatInputs = 2 * kPairsPerOwner * kThreatClasses;  // 263,296
constexpr int kKingZoneOff = kNumSlots + kThreatInputs;             // 265,640
constexpr int kKingRingStates = 12;     // off-board, own x 3, enemy x 4, empty x 4
constexpr int kKingZoneRingInputs = 2 * 8 * kKingRingStates;        // 192
constexpr int kKingZoneCountInputs = 2 * 8 * 16;                    // 256 (atk 0..3 x nonking_def 0..3)
constexpr int kKingZoneSurplusInputs = 2 * 12;                      // 24  (sum max(0, atk - def) 0..11)
constexpr int kKingZoneEscapeInputs = 2 * 9;                        // 18
constexpr int kKingZoneCheckInputs = 2 * 2;                         // 4
constexpr int kKingZoneCheckerProfInputs = 2 * kTypeIds * 8;        // 224 (tid x adj x enemy_def x nonking_cap)
constexpr int kKingZoneDropRingInputs = 2 * kHandKinds * 8 * 2;     // 224
constexpr int kKingZoneCheckDropInputs = 2 * kHandKinds * 4;        // 56
constexpr int kKingZoneOuterRingInputs = 2 * 16 * 3;                // 96  (5x5 outer ring: enemy / att_empty / att_own)
constexpr int kKingZoneOpenRayInputs = 2 * 2 * 8;                   // 32  (open rook/bishop ray empty counts 0..7)
constexpr int kKingZonePinnedInputs = 2 * 3;                        // 6   (pinned own defenders 0, 1, 2+)
constexpr int kKingZoneInputs =
    kKingZoneRingInputs + kKingZoneCountInputs + kKingZoneSurplusInputs +
    kKingZoneEscapeInputs + kKingZoneCheckInputs + kKingZoneCheckerProfInputs +
    kKingZoneDropRingInputs + kKingZoneCheckDropInputs +
    kKingZoneOuterRingInputs + kKingZoneOpenRayInputs + kKingZonePinnedInputs;  // 1132
constexpr int kGroupBInputsFS3 = kKingZoneOff + kKingZoneInputs;                // 266,772

// Rule-agnostic entering-king features (JHBR5-FS4, ValueNet Group B):
// Per side (0 = stm, 1 = opp):
//   0      : king_in_camp (1)
//   1      : king_rank_4 — one rank outside enemy camp (1)
//   2..13  : pieces_in_camp thermometer >= 1..12 (12)
//   14..38 : raw entering-king points thermometer >= 10..34 (25; resolves 24, 27, 28, 31+)
//   39..43 : king_in_camp interactions (pcs>=10, pts>=24, pts>=27, pts>=28, pts>=31) (5)
// Plus 0 asymmetric bits so Group B stays strictly BLACK/WHITE flip-invariant.
constexpr int kEnteringKingOff = kGroupBInputsFS3;                              // 266,772
constexpr int kEnteringKingPerSide = 1 + 1 + 12 + 25 + 5;                       // 44
constexpr int kEnteringKingInputs = 2 * kEnteringKingPerSide;                   // 88
constexpr int kGroupBInputsFS4 = kEnteringKingOff + kEnteringKingInputs;        // 266,860

// Material-balance, hand-power & material-vs-king-pressure features (JHBR5-FS5):
//   0..40   : net material balance (mat_us - mat_them) clamped [-20, +20] (41)
//   41..73  : net hand power (hand_us - hand_them) clamped [-16, +16] (33)
//   74..94  : stm hand power clamped [0, 20] (21)
//   95..115 : opp hand power clamped [0, 20] (21)
//   116..139: 2 kings x 3 mat tiers (<= -4, -3..+3, >= +4) x 4 surplus tiers (0..3+) (24)
constexpr int kMaterialOff = kGroupBInputsFS4;                                  // 266,860
constexpr int kMaterialInputs = 41 + 33 + 21 + 21 + 24;                         // 140
constexpr int kGroupBInputs = kMaterialOff + kMaterialInputs;                   // 267,000
constexpr int kMaxActiveB = 896;        // 40 slots + threat pairs + FS3 king-zone + FS4 EK + FS5 mat

// Threat target class: P 0, L 1, N 2, S 3, gold-like 4, bishop-like 5,
// rook-like 6, king 7.
constexpr int ThreatClass(int tid) {
  switch (tid) {
    case 0: return 7;
    case 1: return 0;
    case 2: return 1;
    case 3: return 2;
    case 4: return 3;
    case 5: return 5;
    case 6: return 6;
    case 7: return 4;
    case 8: case 9: case 10: case 11: return 4;
    case 12: return 5;
    default: return 6;  // 13
  }
}

// ---------------------------------------------------------------------------
// Policy net inputs (FS3, horizontally-mirrored stm frame):
//   [0, 9072)        board piece-square x {plain, att_them, def_us, both}
//   [9072, 9148)     hand slots (76)
//   [9148, 9848)     own-king 5x5 local piece offsets (2 * 14 * 25 = 700)
//   [9848, 10548)    enemy-king 5x5 local piece offsets (2 * 14 * 25 = 700)
//   [10548, 10579)   own check count (3) + checker (tid x adj/slide = 28)
//   [10579, 10771)   both king-ring FS3 non-king-defended statuses (2 * 8 * 12 = 192)
//   [10771, 11027)   both king-ring (atk 0..3 x nonking_def 0..3) (2 * 8 * 16 = 256)
//   [11027, 11083)   checking-drop availability, non-king defended (2 * 7 * 4 = 56)
//   [11083, 11307)   both kings' ring drop threats, undef/def (2 * 7 * 8 * 2 = 224)
//   [11307, 11403)   both kings' 5x5 outer-ring pressure (2 * 16 * 3 = 96)
//   [11403, 11435)   both kings' open rook/bishop corridors (2 * 2 * 8 = 32)
//   [11435, 11441)   both kings' pinned own defenders (2 * 3 = 6)
// ---------------------------------------------------------------------------
constexpr int kPolicyBoardInputs = kBoardSlots * 4;                      // 9072
constexpr int kPolicyHandOff = kPolicyBoardInputs;                       // 9072
constexpr int kPolicyOwnKingLocalOff = kPolicyHandOff + kHandSlots;      // 9148
constexpr int kPolicyKingLocalSize = 2 * kTypeIds * 25;                  // 700
constexpr int kPolicyOppKingLocalOff =
    kPolicyOwnKingLocalOff + kPolicyKingLocalSize;                       // 9848
constexpr int kPolicyCheckOff =
    kPolicyOppKingLocalOff + kPolicyKingLocalSize;                       // 10548
constexpr int kPolicyCheckSize = 3 + kTypeIds * 2;                       // 31
constexpr int kPolicyRingOff = kPolicyCheckOff + kPolicyCheckSize;       // 10579
constexpr int kPolicyCountOff = kPolicyRingOff + kKingZoneRingInputs;    // 10771
constexpr int kPolicyCheckDropOff =
    kPolicyCountOff + kKingZoneCountInputs;                              // 11027
constexpr int kPolicyDropRingOff =
    kPolicyCheckDropOff + kKingZoneCheckDropInputs;                      // 11083
constexpr int kPolicyOuterRingOff =
    kPolicyDropRingOff + kKingZoneDropRingInputs;                        // 11307
constexpr int kPolicyOpenRayOff =
    kPolicyOuterRingOff + kKingZoneOuterRingInputs;                      // 11403
constexpr int kPolicyPinnedOff =
    kPolicyOpenRayOff + kKingZoneOpenRayInputs;                          // 11435
constexpr int kPolicyInputs = kPolicyPinnedOff + kKingZonePinnedInputs;  // 11441
constexpr int kMaxActivePolicy = 384;

// ---------------------------------------------------------------------------
// Move buckets (MB3, horizontally-mirrored stm frame), see move_buckets.cc.
//   Base buckets: plain (8115) + promo (1397) + drop (531) = 10043
//   Context-enriched buckets (before SEE doubling):
//     board (plain + promo = 9512) x {non-check, check}                 = 19024
//     drop  (531) x {normal, enemy_ring, enemy_outer5x5,
//                    attacks_enemy_ring_or_major, own_ring} x {nc, ck}  = 5310
//     total kNumBuckets                                                 = 24334
//   With SEE doubling: kNumBucketsSee = 2 * kNumBuckets                 = 48668
// ---------------------------------------------------------------------------
constexpr int kPlainBuckets = 8115;
constexpr int kPromoBuckets = 1397;
constexpr int kBoardBaseBuckets = kPlainBuckets + kPromoBuckets;         // 9,512
constexpr int kDropBuckets = 531;
constexpr int kBaseBuckets = kBoardBaseBuckets + kDropBuckets;           // 10,043
constexpr int kBoardContextBuckets = 2 * kBoardBaseBuckets;              // 19,024
constexpr int kDropContexts = 10;                                        // 5 zones x 2 check
constexpr int kDropContextBuckets = kDropContexts * kDropBuckets;        // 5,310
constexpr int kNumBuckets = kBoardContextBuckets + kDropContextBuckets;  // 24,334
constexpr int kNumBucketsSee = 2 * kNumBuckets;                          // 48,668
constexpr int kSeeThreshold = -90;

// Map any policy output row index (with or without SEE doubling) back to its
// canonical base move bucket in [0, kBaseBuckets), for factorized training.
constexpr int BaseBucketOf(int row) {
  const int b = row >= kNumBuckets ? row - kNumBuckets : row;
  if (b < kBoardContextBuckets) {
    return b >= kBoardBaseBuckets ? b - kBoardBaseBuckets : b;
  }
  return kBoardBaseBuckets + ((b - kBoardContextBuckets) % kDropBuckets);
}

// ---------------------------------------------------------------------------
// Quantisation & network head constants.
// ---------------------------------------------------------------------------
constexpr int kQA = 128;          // L1 weight scale and activation clamp
constexpr int kDenseQW = 64;      // FS6/MB4 INT8 dense weight scale (shift = 6)
constexpr int kDenseShift = 6;    // log2(kDenseQW)
constexpr int kPolicyShift = 2;   // pairwise product >> 2 in the legacy 1-layer policy net (Monty FACTOR = 32)
constexpr int kPolicyFactor = 32;
constexpr int kPolicyQB = 128;    // policy readout weight scale (legacy 1-layer)
constexpr int kQPst = 256;        // PST skip weight scale
constexpr int kValueStacks = 8;   // phase-conditioned output stacks (L2 -> L3/Res -> L4)
constexpr int kValueL2 = 32;
constexpr int kMaxValueL2 = 512;
constexpr int kValueL3 = 64;
constexpr int kMaxValueL3 = 128;
constexpr int kMaxValueResBlocks = 4;
constexpr int kMaxEvalBatch = 32;
constexpr int kPolicyMoveFeats = 24;
constexpr int kMaxPolicyH1 = 1024;
constexpr int kMaxPolicyH2 = 512;

// FS7 81-square INT8 Spatial Token-Mixer ValueNet constants.
constexpr int kSpatialEmbQ = 1024;        // 8 * kQA (shift = 3)
constexpr int kSpatialEmbShift = 3;
constexpr int kSpatialTokens = 81;
constexpr int kSpatialTokensPad = 96;     // padded to multiple of 16 for GemmI8I8
constexpr int kSpatialSqTokens = 113;     // 28 piece_ids x 4 atk/def flags + 1 empty
constexpr int kSpatialCtxInputs = kPolicyInputs - kPolicyOwnKingLocalOff;  // 2293
constexpr int kMaxSpatialChannels = 128;
constexpr int kMaxSpatialBlocks = 4;

enum class EkMode : uint8_t {
  kNone = 0,       // Legacy FS3 (266,772 Group B inputs, HalfKP)
  kFs4All = 1,     // Legacy FS4 (266,860 Group B inputs, ungated EK, HalfKP)
  kFs4Gated = 2,   // Legacy FS4G (266,860 Group B inputs, gated EK, HalfKP)
  kFs5 = 3,        // FS5 (267,000 Group B inputs, HalfKA + gated EK + material/hand-vs-king)
};

constexpr bool HasHalfKA(EkMode m) { return m == EkMode::kFs5; }
constexpr bool HasMaterialFeatures(EkMode m) { return m == EkMode::kFs5; }

struct Wdl {
  float win = 0.0f;
  float draw = 0.0f;
  float loss = 0.0f;
  // Predicted remaining plies from optional Moves-Left Head (< 0 if absent).
  float moves_left = -1.0f;
  float Score() const { return win + 0.5f * draw; }
};

// Perspective & horizontal-mirroring helpers.
// FrameSq maps a real square into frame p (180° rotation for WHITE).
// MirrorSq mirrors file x -> 8 - x while preserving rank.
constexpr int FrameSq(Color p, Square sq) {
  return p == BLACK ? sq.as_idx() : 80 - sq.as_idx();
}
constexpr int OwnSq(Color c, Square sq) { return FrameSq(c, sq); }
constexpr int MirrorSq(int sq) { return (8 - (sq / 9)) * 9 + (sq % 9); }
constexpr bool ShouldMirrorKingSq(int frame_ksq) { return (frame_ksq / 9) > 4; }
constexpr int CanonicalKingBucket(int frame_ksq) {
  return ShouldMirrorKingSq(frame_ksq) ? MirrorSq(frame_ksq) : frame_ksq;
}
constexpr int FrameSqM(Color p, Square sq, bool mirror) {
  const int f = FrameSq(p, sq);
  return mirror ? MirrorSq(f) : f;
}

// A fixed-capacity list of active feature indices.
template <int N>
struct FeatureList {
  int n = 0;
  int idx[N];
  void Push(int i) { idx[n++] = i; }
  void Clear() { n = 0; }
};

// One-time table construction (after lczero::ShogiTables::Init()).
void Init();

// Identifiers of the compiled mappings, stored in weight-file headers.
uint32_t FeatureSetId();
uint32_t ValueFeatureSetId();
uint32_t ValueFeatureSetIdFS4G();
uint32_t ValueFeatureSetIdFS4();
uint32_t ValueFeatureSetIdFS3();
uint32_t PolicyFeatureSetId();
uint32_t BucketTableId(bool see_doubling);

}  // namespace jhbr5::nnue
