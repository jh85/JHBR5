#!/usr/bin/env python3
"""Pure-Python reference for the JHBR5 NNUE (FS2 / MB2) feature and move-bucket mappings.

This file deliberately shares no code with the engine: it has its own sfen
parser, attack generator and table construction. It runs `dump_nnue_features`
on a position file and checks every feature index and bucket bit-for-bit.
It also recomputes the feature-set id.

Usage: test_nnue_features_ref.py <dump_nnue_features binary> <sfen file>
"""
import struct
import subprocess
import sys

BLACK, WHITE = 0, 1
# JHBR3 piece type idx: P1 L2 N3 S4 B5 R6 G7 K8, promoted = idx | 8 (9..14).
CHAR_TO_IDX = {"P": 1, "L": 2, "N": 3, "S": 4, "B": 5, "R": 6, "G": 7, "K": 8}
HAND_MAX = [18, 4, 4, 4, 2, 2, 4]
HAND_OFF = [0, 18, 22, 26, 30, 32, 34]
NUM_SLOTS = 76 + 2 * 14 * 81
KING_BUCKETS = 45
VALUE_STACKS = 8
PAIRS_PER_OWNER = 8228
THREAT_CLASSES = 16
KING_ZONE_OFF = NUM_SLOTS + 2 * PAIRS_PER_OWNER * THREAT_CLASSES
KING_ZONE_INPUTS = 192 + 256 + 24 + 18 + 4 + 224 + 224 + 56 + 96 + 32 + 6
ENTERING_KING_INPUTS = 2 * 44
MATERIAL_OFF = KING_ZONE_OFF + KING_ZONE_INPUTS + ENTERING_KING_INPUTS
MATERIAL_INPUTS = 41 + 33 + 21 + 21 + 24
GROUP_A = KING_BUCKETS * NUM_SLOTS
GROUP_B = MATERIAL_OFF + MATERIAL_INPUTS
BOARD_MAT_W = [0, 1, 3, 4, 5, 8, 10, 6, 6, 6, 6, 6, 11, 13]
HAND_MAT_W = [1, 3, 4, 5, 8, 10, 6]

POLICY_BOARD = 2 * 14 * 81 * 4
POLICY_HAND_OFF = POLICY_BOARD
POLICY_OWN_KING_OFF = POLICY_HAND_OFF + 76
POLICY_OPP_KING_OFF = POLICY_OWN_KING_OFF + 700
POLICY_CHECK_OFF = POLICY_OPP_KING_OFF + 700
POLICY_RING_OFF = POLICY_CHECK_OFF + 31
POLICY_COUNT_OFF = POLICY_RING_OFF + 192
POLICY_CHECK_DROP_OFF = POLICY_COUNT_OFF + 256
POLICY_DROP_RING_OFF = POLICY_CHECK_DROP_OFF + 56
POLICY_OUTER_RING_OFF = POLICY_DROP_RING_OFF + 224
POLICY_OPEN_RAY_OFF = POLICY_OUTER_RING_OFF + 96
POLICY_PINNED_OFF = POLICY_OPEN_RAY_OFF + 32
POLICY_INPUTS = POLICY_PINNED_OFF + 6

BOARD_BASE_BUCKETS = 8115 + 1397
DROP_BUCKETS = 531
BASE_BUCKETS = BOARD_BASE_BUCKETS + DROP_BUCKETS
BOARD_CTX_BUCKETS = 2 * BOARD_BASE_BUCKETS
NUM_BUCKETS = BOARD_CTX_BUCKETS + 10 * DROP_BUCKETS
SEE_THRESHOLD = -90
CLS = {0: 7, 1: 0, 2: 1, 3: 2, 4: 3, 5: 5, 6: 6, 7: 4, 8: 4, 9: 4, 10: 4, 11: 4, 12: 5, 13: 6}
RING_DIRS = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
OUTER_DIRS = [
    (-2, -2), (-1, -2), (0, -2), (1, -2), (2, -2),
    (-2, -1), (2, -1), (-2, 0), (2, 0), (-2, 1), (2, 1),
    (-2, 2), (-1, 2), (0, 2), (1, 2), (2, 2),
]


def tid(idx):
    return 0 if idx == 8 else (idx if idx < 8 else idx - 1)


def sq_of(file, rank):
    return file * 9 + rank


def frame_sq(p, sq):
    return sq if p == BLACK else 80 - sq


def mirror_sq(sq):
    f, r = divmod(sq, 9)
    return (8 - f) * 9 + r


def should_mirror(ksq):
    return (ksq // 9) > 4


def frame_sq_m(p, sq, mirror):
    f = frame_sq(p, sq)
    return mirror_sq(f) if mirror else f


# --- attacks -----------------------------------------------------------------
GOLD = [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1)]
STEPS = {
    1: [(0, -1)],
    3: [(-1, -2), (1, -2)],
    4: [(0, -1), (-1, -1), (1, -1), (-1, 1), (1, 1)],
    7: GOLD, 9: GOLD, 10: GOLD, 11: GOLD, 12: GOLD,
    8: [(df, dr) for df in (-1, 0, 1) for dr in (-1, 0, 1) if (df, dr) != (0, 0)],
}
DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
ORTH = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def attacks(idx, color, sq, occ):
    """Squares attacked by a piece of type idx/colour on sq given occupancy set."""
    f, r = divmod(sq, 9)
    sign = 1 if color == BLACK else -1
    out = set()

    def step(dirs):
        for df, dr in dirs:
            ff, rr = f + df * sign, r + dr * sign
            if 0 <= ff < 9 and 0 <= rr < 9:
                out.add(sq_of(ff, rr))

    def slide(dirs):
        for df, dr in dirs:
            ff, rr = f + df * sign, r + dr * sign
            while 0 <= ff < 9 and 0 <= rr < 9:
                s = sq_of(ff, rr)
                out.add(s)
                if s in occ:
                    break
                ff, rr = ff + df * sign, rr + dr * sign

    if idx in STEPS:
        step(STEPS[idx])
    if idx == 2:
        slide([(0, -1)])
    if idx in (5, 13):
        slide(DIAG)
    if idx in (6, 14):
        slide(ORTH)
    if idx == 13:
        step(ORTH)
    if idx == 14:
        step(DIAG)
    return out


# --- tables ------------------------------------------------------------------
def build_tables():
    dest = [[None for _ in range(81)] for _ in range(14)]
    off = [[0] * 81 for _ in range(14)]
    running = 0
    for t in range(14):
        idx = 8 if t == 0 else (t if t < 8 else t + 1)
        for s in range(81):
            dest[t][s] = attacks(idx, BLACK, s, set())
            off[t][s] = running
            running += len(dest[t][s])
    assert running == PAIRS_PER_OWNER, running

    zone = {sq_of(f, r) for f in range(9) for r in range(3)}
    rank0 = {sq_of(f, 0) for f in range(9)}
    rank01 = rank0 | {sq_of(f, 1) for f in range(9)}
    plain, plain_off, promo, promo_off = [], [], [], []
    running = 0
    for t in range(14):
        plain.append([]); plain_off.append([])
        for s in range(81):
            d = set(dest[t][s])
            if t in (1, 2):
                d -= rank0
            if t == 3:
                d -= rank01
            plain[t].append(d); plain_off[t].append(running); running += len(d)
    assert running == 8115, running
    for t in range(14):
        promo.append([]); promo_off.append([])
        for s in range(81):
            d = set()
            if 1 <= t <= 6:
                d = set(dest[t][s]) if s in zone else set(dest[t][s]) & zone
            promo[t].append(d); promo_off[t].append(running); running += len(d)
    assert running == BOARD_BASE_BUCKETS, running
    drop, drop_off = [], []
    allsq = set(range(81))
    for h in range(7):
        d = set(allsq)
        if h in (0, 1):
            d -= rank0
        if h == 2:
            d -= rank01
        drop.append(d); drop_off.append(running); running += len(d)
    assert running == BASE_BUCKETS, running
    return dict(dest=dest, off=off, plain=plain, plain_off=plain_off, promo=promo,
                promo_off=promo_off, drop=drop, drop_off=drop_off)


T = build_tables()


def rank_in(dset, to):
    return sum(1 for s in dset if s < to)


def pair_index(t, own_from, own_to):
    assert own_to in T["dest"][t][own_from]
    return T["off"][t][own_from] + rank_in(T["dest"][t][own_from], own_to)


def fnv1a(h, data):
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def feature_set_id():
    h = 2166136261
    h = fnv1a(h, b"JHBR5-FS5")
    for v in (KING_BUCKETS, VALUE_STACKS, NUM_SLOTS, GROUP_A, GROUP_B,
              KING_ZONE_INPUTS, ENTERING_KING_INPUTS, MATERIAL_INPUTS,
              POLICY_INPUTS, THREAT_CLASSES):
        h = fnv1a(h, struct.pack("<i", v))
    flat = b"".join(struct.pack("<i", T["off"][t][s]) for t in range(14) for s in range(81))
    return fnv1a(h, flat)


# --- position ----------------------------------------------------------------
class Pos:
    def __init__(self, sfen):
        parts = sfen.split()
        self.board = {}  # sq -> (color, idx)
        rows = parts[0].split("/")
        assert len(rows) == 9
        for rank, row in enumerate(rows):
            file = 8
            promoted = False
            for ch in row:
                if ch.isdigit():
                    file -= int(ch)
                elif ch == "+":
                    promoted = True
                else:
                    color = BLACK if ch.isupper() else WHITE
                    idx = CHAR_TO_IDX[ch.upper()] | (8 if promoted else 0)
                    self.board[sq_of(file, rank)] = (color, idx)
                    promoted = False
                    file -= 1
        self.stm = BLACK if parts[1] == "b" else WHITE
        self.hand = {BLACK: [0] * 7, WHITE: [0] * 7}
        if parts[2] != "-":
            n = 0
            for ch in parts[2]:
                if ch.isdigit():
                    n = n * 10 + int(ch)
                else:
                    c = BLACK if ch.isupper() else WHITE
                    self.hand[c][CHAR_TO_IDX[ch.upper()] - 1] += max(n, 1)
                    n = 0
        self.occ = set(self.board)
        self.king = {}
        for s, (c, idx) in self.board.items():
            if idx == 8:
                self.king[c] = s

    def attacked_by(self, color, include_king=True):
        out = set()
        for s, (c, idx) in self.board.items():
            if c == color and (include_king or idx != 8):
                out |= attacks(idx, c, s, self.occ)
        return out

    def attackers_to(self, target_sq, color, include_king=True):
        out = set()
        for s, (c, idx) in self.board.items():
            if c == color and (include_king or idx != 8) and target_sq in attacks(idx, c, s, self.occ):
                out.add(s)
        return out

    def pinned_own_count(self, kc):
        if kc not in self.king:
            return 0
        ksq = self.king[kc]
        kf, kr = divmod(ksq, 9)
        enemy = 1 - kc
        pinned = set()
        # Orth (rook=6, dragon=14) and lance (2)
        for df, dr in ORTH:
            first_sq = None
            f, r = kf + df, kr + dr
            while 0 <= f < 9 and 0 <= r < 9:
                sq = sq_of(f, r)
                if sq in self.board:
                    c, idx = self.board[sq]
                    if first_sq is None:
                        first_sq = (sq, c)
                    else:
                        if c == enemy:
                            is_rook = idx in (6, 14)
                            is_lance = (idx == 2 and df == 0 and ((enemy == BLACK and dr == 1) or (enemy == WHITE and dr == -1)))
                            if (is_rook or is_lance) and first_sq[1] == kc:
                                pinned.add(first_sq[0])
                        break
                f += df
                r += dr
        # Diag (bishop=5, horse=13)
        for df, dr in DIAG:
            first_sq = None
            f, r = kf + df, kr + dr
            while 0 <= f < 9 and 0 <= r < 9:
                sq = sq_of(f, r)
                if sq in self.board:
                    c, idx = self.board[sq]
                    if first_sq is None:
                        first_sq = (sq, c)
                    else:
                        if c == enemy and idx in (5, 13) and first_sq[1] == kc:
                            pinned.add(first_sq[0])
                        break
                f += df
                r += dr
        return len(pinned)


def slot(owner, t, fsq):
    return 76 + (owner * 14 + t) * 81 + fsq


def hand_slot(owner, h, k):
    return owner * 38 + HAND_OFF[h] + k - 1


def ring_state(pos, kc, rsq, att_enemy, att_def):
    if rsq in pos.board:
        c, _ = pos.board[rsq]
        if c == kc:
            return 2 if rsq in att_enemy else 1
        return 3
    return 4 + (2 if rsq in att_enemy else 0) + (1 if rsq in att_def else 0)


def ring_state_fs3(pos, kc, rsq, att_enemy, att_def_nk):
    if rsq in pos.board:
        c, _ = pos.board[rsq]
        ae = rsq in att_enemy
        ad = rsq in att_def_nk
        if c == kc:
            if not ae:
                return 1
            return 2 if ad else 3
        return 4 + (2 if ae else 0) + (0 if ad else 1)
    return 8 + (2 if rsq in att_enemy else 0) + (1 if rsq in att_def_nk else 0)


def best_check_drop_state(chk_sq, att_enemy, att_def):
    if chk_sq & (att_enemy - att_def):
        return 3
    if chk_sq & (att_enemy & att_def):
        return 2
    if chk_sq - att_enemy - att_def:
        return 1
    return 0


def group_a(pos, p):
    ksq = frame_sq(p, pos.king[p]) if p in pos.king else 0
    mir = should_mirror(ksq)
    kb = mirror_sq(ksq) if mir else ksq
    base = kb * NUM_SLOTS
    out = []
    for s, (c, idx) in pos.board.items():
        if idx == 8 and c == p:
            continue
        out.append(base + slot(int(c != p), tid(idx), frame_sq_m(p, s, mir)))
    for c in (BLACK, WHITE):
        for h in range(7):
            for k in range(1, pos.hand[c][h] + 1):
                out.append(base + hand_slot(int(c != p), h, k))
    return sorted(out)


def group_b(pos):
    stm = pos.stm
    out = []
    mat_total = [0, 0]
    hand_mat = [0, 0]
    for s, (c, idx) in pos.board.items():
        owner = int(c != stm)
        t = tid(idx)
        out.append(slot(owner, t, frame_sq(stm, s)))
        mat_total[owner] += BOARD_MAT_W[t]
    for c in (BLACK, WHITE):
        owner = int(c != stm)
        for h in range(7):
            cnt = pos.hand[c][h]
            if cnt > 0:
                hm = cnt * HAND_MAT_W[h]
                mat_total[owner] += hm
                hand_mat[owner] += hm
                for k in range(1, cnt + 1):
                    out.append(hand_slot(owner, h, k))
    for s, (c, idx) in pos.board.items():
        owner = int(c != stm)
        for to in attacks(idx, c, s, pos.occ) & pos.occ:
            tc, tidx = pos.board[to]
            cls = (8 if tc != stm else 0) + CLS[tid(tidx)]
            pair = pair_index(tid(idx), frame_sq(c, s), frame_sq(c, to))
            out.append(NUM_SLOTS + ((owner * PAIRS_PER_OWNER + pair) * THREAT_CLASSES + cls))

    att_by = {BLACK: pos.attacked_by(BLACK), WHITE: pos.attacked_by(WHITE)}
    att_nk = {BLACK: pos.attacked_by(BLACK, include_king=False),
              WHITE: pos.attacked_by(WHITE, include_king=False)}
    all_sq = set(range(81))
    empty_sq = all_sq - pos.occ
    king_surplus = [0, 0]
    for ko in (0, 1):
        kc = stm if ko == 0 else 1 - stm
        atk = 1 - kc
        if kc not in pos.king:
            continue
        ksq = pos.king[kc]
        att_enemy = att_by[atk]
        att_def_nk = att_nk[kc]
        own_k = frame_sq(kc, ksq)
        kf, kr = divmod(own_k, 9)
        esc = 0
        surplus = 0
        ring_set = set()
        for d, (df, dr) in enumerate(RING_DIRS):
            nf, nr = kf + df, kr + dr
            if 0 <= nf < 9 and 0 <= nr < 9:
                fsq = sq_of(nf, nr)
                rsq = fsq if kc == BLACK else 80 - fsq
                ring_set.add(rsq)
                st = ring_state_fs3(pos, kc, rsq, att_enemy, att_def_nk)
                if not (rsq in pos.board and pos.board[rsq][0] == kc) and rsq not in att_enemy:
                    esc += 1
                ac_raw = len(pos.attackers_to(rsq, atk, include_king=True))
                dc_raw = len(pos.attackers_to(rsq, kc, include_king=False))
                out.append(KING_ZONE_OFF + 192 + ((ko * 8 + d) * 16 + min(ac_raw, 3) * 4 + min(dc_raw, 3)))
                if ac_raw > dc_raw:
                    surplus += ac_raw - dc_raw
                if st >= 10:
                    undef = 1 if st == 10 else 0
                    for h in range(7):
                        if pos.hand[atk][h] > 0:
                            out.append(KING_ZONE_OFF + 718 + (((ko * 7 + h) * 8 + d) * 2 + undef))
            else:
                st = 0
            out.append(KING_ZONE_OFF + (ko * 8 + d) * 12 + st)
        king_surplus[ko] = surplus
        out.append(KING_ZONE_OFF + 448 + ko * 12 + min(surplus, 11))
        out.append(KING_ZONE_OFF + 472 + ko * 9 + esc)
        checkers = pos.attackers_to(ksq, atk)
        if checkers:
            out.append(KING_ZONE_OFF + 490 + ko * 2 + (1 if len(checkers) > 1 else 0))
            seen_prof = set()
            for csq in checkers:
                ctid = tid(pos.board[csq][1])
                adj = 1 if csq in ring_set else 0
                edef = 1 if csq in att_enemy else 0
                nkcap = 1 if csq in att_def_nk else 0
                idx_p = KING_ZONE_OFF + 494 + ((ko * 14 + ctid) * 8 + adj * 4 + edef * 2 + nkcap)
                if idx_p not in seen_prof:
                    seen_prof.add(idx_p)
                    out.append(idx_p)
        for h in range(7):
            if pos.hand[atk][h] == 0:
                continue
            chk_sq = attacks(h + 1, kc, ksq, pos.occ) & empty_sq
            if chk_sq:
                best = best_check_drop_state(chk_sq, att_enemy, att_def_nk)
                out.append(KING_ZONE_OFF + 942 + (ko * 7 + h) * 4 + best)
        for o, (df, dr) in enumerate(OUTER_DIRS):
            nf, nr = kf + df, kr + dr
            if 0 <= nf < 9 and 0 <= nr < 9:
                fsq = sq_of(nf, nr)
                osq = fsq if kc == BLACK else 80 - fsq
                if osq in pos.board:
                    if pos.board[osq][0] == atk:
                        out.append(KING_ZONE_OFF + 998 + (ko * 16 + o) * 3 + 0)
                    elif osq in att_enemy:
                        out.append(KING_ZONE_OFF + 998 + (ko * 16 + o) * 3 + 2)
                elif osq in att_enemy:
                    out.append(KING_ZONE_OFF + 998 + (ko * 16 + o) * 3 + 1)
        rook_open = min(len(attacks(6, BLACK, ksq, pos.occ) & empty_sq), 7)
        bishop_open = min(len(attacks(5, BLACK, ksq, pos.occ) & empty_sq), 7)
        out.append(KING_ZONE_OFF + 1094 + (ko * 2 + 0) * 8 + rook_open)
        out.append(KING_ZONE_OFF + 1094 + (ko * 2 + 1) * 8 + bishop_open)
        out.append(KING_ZONE_OFF + 1126 + ko * 3 + min(pos.pinned_own_count(kc), 2))

    # FS4 rule-agnostic entering-king features
    ek_off = KING_ZONE_OFF + 1132
    for ko in (0, 1):
        kc = stm if ko == 0 else 1 - stm
        base = ek_off + ko * 44
        if kc not in pos.king:
            continue
        ksq = pos.king[kc]
        kr = frame_sq(kc, ksq) % 9
        if kr > 3:
            continue
        king_in_camp = kr <= 2
        if king_in_camp:
            out.append(base + 0)
        elif kr == 3:
            out.append(base + 1)
        pcs_in_camp = 0
        major_in_camp = 0
        for s, (c, idx) in pos.board.items():
            if c != kc or idx == 8:
                continue
            if (frame_sq(kc, s) % 9) <= 2:
                pcs_in_camp += 1
                if idx in (5, 6, 13, 14):  # B, R, +B, +R
                    major_in_camp += 1
        minor_in_camp = pcs_in_camp - major_in_camp
        pts = major_in_camp * 5 + minor_in_camp
        # hand: 0 P, 1 L, 2 N, 3 S, 4 B, 5 R, 6 G
        h = pos.hand[kc]
        pts += h[0] + h[1] + h[2] + h[3] + h[6] + (h[4] + h[5]) * 5
        for k in range(min(pcs_in_camp, 12)):
            out.append(base + 2 + k)
        for p in range(10, min(pts, 34) + 1):
            out.append(base + 14 + (p - 10))
        if king_in_camp:
            if pcs_in_camp >= 10:
                out.append(base + 39)
            if pts >= 24:
                out.append(base + 40)
            if pts >= 27:
                out.append(base + 41)
            if pts >= 28:
                out.append(base + 42)
            if pts >= 31:
                out.append(base + 43)

    # FS5 material-balance, hand-power & material-vs-king-pressure features
    mat_diff = mat_total[0] - mat_total[1]
    hand_diff = hand_mat[0] - hand_mat[1]
    out.append(MATERIAL_OFF + 0 + max(-20, min(20, mat_diff)) + 20)
    out.append(MATERIAL_OFF + 41 + max(-16, min(16, hand_diff)) + 16)
    out.append(MATERIAL_OFF + 74 + min(hand_mat[0], 20))
    out.append(MATERIAL_OFF + 95 + min(hand_mat[1], 20))
    mat_tier = 0 if mat_diff <= -4 else (2 if mat_diff >= 4 else 1)
    for ko in (0, 1):
        kc = stm if ko == 0 else 1 - stm
        if kc not in pos.king:
            continue
        out.append(MATERIAL_OFF + 116 + ko * 12 + mat_tier * 4 + min(king_surplus[ko], 3))
    return sorted(out)


def policy(pos):
    stm = pos.stm
    own_ksq = pos.king.get(stm)
    opp_ksq = pos.king.get(1 - stm)
    mir = should_mirror(frame_sq(stm, own_ksq) if own_ksq is not None else 0)
    att = pos.attacked_by(1 - stm)
    dfd = pos.attacked_by(stm)
    att_nk = {BLACK: pos.attacked_by(BLACK, include_king=False),
              WHITE: pos.attacked_by(WHITE, include_king=False)}
    own_km = frame_sq_m(stm, own_ksq, mir) if own_ksq is not None else None
    opp_km = frame_sq_m(stm, opp_ksq, mir) if opp_ksq is not None else None
    out = []
    for s, (c, idx) in pos.board.items():
        owner = int(c != stm)
        t = tid(idx)
        msq = frame_sq_m(stm, s, mir)
        flags = (1 if s in att else 0) + (2 if s in dfd else 0)
        out.append((owner * 14 + t) * 81 + msq + 2268 * flags)
        sf, sr = divmod(msq, 9)
        if own_km is not None and s != own_ksq:
            df, dr = sf - own_km // 9, sr - own_km % 9
            if -2 <= df <= 2 and -2 <= dr <= 2:
                out.append(POLICY_OWN_KING_OFF + (owner * 14 + t) * 25 + (df + 2) * 5 + (dr + 2))
        if opp_km is not None and s != opp_ksq:
            df, dr = sf - opp_km // 9, sr - opp_km % 9
            if -2 <= df <= 2 and -2 <= dr <= 2:
                out.append(POLICY_OPP_KING_OFF + (owner * 14 + t) * 25 + (df + 2) * 5 + (dr + 2))
    for c in (BLACK, WHITE):
        for h in range(7):
            for k in range(1, pos.hand[c][h] + 1):
                out.append(POLICY_HAND_OFF + hand_slot(int(c != stm), h, k))
    if own_ksq is not None:
        checkers = pos.attackers_to(own_ksq, 1 - stm)
        out.append(POLICY_CHECK_OFF + min(len(checkers), 2))
        own_ring = attacks(8, BLACK, own_ksq, set())
        seen = set()
        for csq in checkers:
            ct = tid(pos.board[csq][1])
            is_far = 0 if csq in own_ring else 1
            code = ct * 2 + is_far
            if code not in seen:
                seen.add(code)
                out.append(POLICY_CHECK_OFF + 3 + code)
    else:
        out.append(POLICY_CHECK_OFF + 0)

    empty_sq = set(range(81)) - pos.occ
    for ko in (0, 1):
        kc = stm if ko == 0 else 1 - stm
        atk = 1 - kc
        ksq = own_ksq if ko == 0 else opp_ksq
        if ksq is None:
            continue
        mksq = own_km if ko == 0 else opp_km
        kf, kr = divmod(mksq, 9)
        dr_sign = 1 if ko == 0 else -1
        att_enemy = att if ko == 0 else dfd
        att_def_nk = att_nk[kc]
        for d, (df, dr) in enumerate(RING_DIRS):
            nf, nr = kf + df, kr + dr * dr_sign
            if 0 <= nf < 9 and 0 <= nr < 9:
                mf = sq_of(nf, nr)
                fsq = mirror_sq(mf) if mir else mf
                rsq = fsq if stm == BLACK else 80 - fsq
                st = ring_state_fs3(pos, kc, rsq, att_enemy, att_def_nk)
                ac = min(len(pos.attackers_to(rsq, atk, include_king=True)), 3)
                dc = min(len(pos.attackers_to(rsq, kc, include_king=False)), 3)
                out.append(POLICY_COUNT_OFF + ((ko * 8 + d) * 16 + ac * 4 + dc))
                if st >= 10:
                    undef = 1 if st == 10 else 0
                    for h in range(7):
                        if pos.hand[atk][h] > 0:
                            out.append(POLICY_DROP_RING_OFF + (((ko * 7 + h) * 8 + d) * 2 + undef))
            else:
                st = 0
            out.append(POLICY_RING_OFF + (ko * 8 + d) * 12 + st)
        for h in range(7):
            if pos.hand[atk][h] == 0:
                continue
            chk_sq = attacks(h + 1, kc, ksq, pos.occ) & empty_sq
            if chk_sq:
                best = best_check_drop_state(chk_sq, att_enemy, att_def_nk)
                out.append(POLICY_CHECK_DROP_OFF + (ko * 7 + h) * 4 + best)
        for o, (df, dr) in enumerate(OUTER_DIRS):
            nf, nr = kf + df, kr + dr * dr_sign
            if 0 <= nf < 9 and 0 <= nr < 9:
                mf = sq_of(nf, nr)
                fsq = mirror_sq(mf) if mir else mf
                osq = fsq if stm == BLACK else 80 - fsq
                if osq in pos.board:
                    if pos.board[osq][0] == atk:
                        out.append(POLICY_OUTER_RING_OFF + (ko * 16 + o) * 3 + 0)
                    elif osq in att_enemy:
                        out.append(POLICY_OUTER_RING_OFF + (ko * 16 + o) * 3 + 2)
                elif osq in att_enemy:
                    out.append(POLICY_OUTER_RING_OFF + (ko * 16 + o) * 3 + 1)
        rook_open = min(len(attacks(6, BLACK, ksq, pos.occ) & empty_sq), 7)
        bishop_open = min(len(attacks(5, BLACK, ksq, pos.occ) & empty_sq), 7)
        out.append(POLICY_OPEN_RAY_OFF + (ko * 2 + 0) * 8 + rook_open)
        out.append(POLICY_OPEN_RAY_OFF + (ko * 2 + 1) * 8 + bishop_open)
        out.append(POLICY_PINNED_OFF + ko * 3 + min(pos.pinned_own_count(kc), 2))
    return sorted(out)


def parse_usi_sq(s):
    return sq_of(int(s[0]) - 1, ord(s[1]) - ord("a"))


def move_gives_check(pos, usi):
    stm = pos.stm
    eks = pos.king.get(1 - stm)
    if eks is None:
        return False
    if usi[1] == "*":
        idx = CHAR_TO_IDX[usi[0]]
        to_real = parse_usi_sq(usi[2:4])
        return eks in attacks(idx, stm, to_real, pos.occ)
    frm_real = parse_usi_sq(usi[0:2])
    to_real = parse_usi_sq(usi[2:4])
    idx = pos.board[frm_real][1]
    if usi.endswith("+"):
        idx |= 8
    occ2 = (pos.occ - {frm_real}) | {to_real}
    if eks in attacks(idx, stm, to_real, occ2):
        return True
    # Check discovered check by any other piece of stm on occ2 (that did not already attack eks).
    for s, (c, pidx) in pos.board.items():
        if c == stm and s != frm_real and eks in attacks(pidx, stm, s, occ2) and eks not in attacks(pidx, stm, s, pos.occ):
            return True
    return False


def bucket(pos, usi):
    stm = pos.stm
    own_ksq = pos.king.get(stm)
    opp_ksq = pos.king.get(1 - stm)
    mir = should_mirror(frame_sq(stm, own_ksq) if own_ksq is not None else 0)
    chk = move_gives_check(pos, usi)
    if usi[1] == "*":
        h = CHAR_TO_IDX[usi[0]] - 1
        to_real = parse_usi_sq(usi[2:4])
        to = frame_sq_m(stm, to_real, mir)
        drop_base = (T["drop_off"][h] - BOARD_BASE_BUCKETS) + rank_in(T["drop"][h], to)
        opp_ring = attacks(8, BLACK, opp_ksq, set()) if opp_ksq is not None else set()
        opp_outer = set()
        if opp_ksq is not None:
            ef, er = divmod(opp_ksq, 9)
            for df, dr in OUTER_DIRS:
                nf, nr = ef + df, er + dr
                if 0 <= nf < 9 and 0 <= nr < 9:
                    opp_outer.add(sq_of(nf, nr))
        enemy_targets = set(opp_ring)
        if opp_ksq is not None:
            for s, (c, idx) in pos.board.items():
                if c == 1 - stm and idx in (5, 6, 13, 14):
                    enemy_targets.add(s)
        own_ring = attacks(8, BLACK, own_ksq, set()) if own_ksq is not None else set()
        if to_real in opp_ring:
            zone = 1
        elif to_real in opp_outer:
            zone = 2
        elif enemy_targets and (attacks(h + 1, stm, to_real, pos.occ) & enemy_targets):
            zone = 3
        elif to_real in own_ring:
            zone = 4
        else:
            zone = 0
        ctx = zone * 2 + (1 if chk else 0)
        return BOARD_CTX_BUCKETS + ctx * DROP_BUCKETS + drop_base
    frm_real = parse_usi_sq(usi[0:2])
    to_real = parse_usi_sq(usi[2:4])
    to = frame_sq_m(stm, to_real, mir)
    t = tid(pos.board[frm_real][1])
    frm = frame_sq_m(stm, frm_real, mir)
    if usi.endswith("+"):
        base = T["promo_off"][t][frm] + rank_in(T["promo"][t][frm], to)
    else:
        base = T["plain_off"][t][frm] + rank_in(T["plain"][t][frm], to)
    return base + (BOARD_BASE_BUCKETS if chk else 0)


def main():
    binary, sfens = sys.argv[1], sys.argv[2]
    out = subprocess.run([binary, sfens], capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    fs = int(lines[0].split()[1])
    fails = 0
    if fs != feature_set_id():
        print(f"FAIL feature set id: engine {fs} reference {feature_set_id()}")
        fails += 1
    i, positions = 1, 0
    while i < len(lines):
        assert lines[i].startswith("S ")
        sfen = lines[i][2:]
        pos = Pos(sfen)
        got = {}
        i += 1
        moves = []
        while lines[i] != "E":
            tag = lines[i].split()[0]
            if tag == "M":
                _, usi, bk, _see = lines[i].split()
                moves.append((usi, int(bk)))
            else:
                vals = [int(x) for x in lines[i].split()[2:]]
                got[tag] = sorted(vals)
            i += 1
        i += 1
        positions += 1
        exp = {
            "A_us": group_a(pos, pos.stm),
            "A_them": group_a(pos, 1 - pos.stm),
            "B": group_b(pos),
            "P": policy(pos),
        }
        for k, v in exp.items():
            if got[k] != v:
                fails += 1
                if fails < 10:
                    print(f"FAIL {k} {sfen}\n  engine {got[k]}\n  ref    {v}")
        for usi, bk in moves:
            rb = bucket(pos, usi)
            if rb != bk:
                fails += 1
                if fails < 10:
                    print(f"FAIL bucket {sfen} {usi}: engine {bk} ref {rb}")
    print(f"test_nnue_features_ref: {positions} positions, {'FAILED' if fails else 'ok'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
