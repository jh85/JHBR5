// Hand-made static exchange evaluation cases.

#include <cstdio>
#include <string>

#include "shogi/bitboard.h"
#include "shogi/board.h"

using lczero::Move;
using lczero::ShogiBoard;

namespace {

int failures = 0;

void Expect(const char* sfen, const char* usi, int threshold, bool expected) {
  ShogiBoard b;
  if (!b.SetFromSfen(sfen)) {
    std::printf("FAIL parse %s\n", sfen);
    ++failures;
    return;
  }
  const bool got = b.SeeGe(Move::Parse(usi), threshold);
  if (got != expected) {
    std::printf("FAIL %s %s thr=%d: got %d expected %d\n", sfen, usi, threshold, got, expected);
    ++failures;
  }
}

}  // namespace

int main() {
  lczero::ShogiTables::Init();

  // A: R5i x p5e, gold on 5d recaptures: 90 - 990 = -900.
  const char* a = "4k4/9/9/4g4/4p4/9/9/9/4R3K b - 1";
  Expect(a, "5i5e", 0, false);
  Expect(a, "5i5e", -900, true);
  Expect(a, "5i5e", -899, false);

  // B: undefended pawn: +90.
  const char* bpos = "4k4/9/9/9/4p4/9/9/9/4R3K b - 1";
  Expect(bpos, "5i5e", 0, true);
  Expect(bpos, "5i5e", 90, true);
  Expect(bpos, "5i5e", 91, false);

  // C: drops. P*5e is attacked by the gold on 5d (white gold attacks 5e):
  // the dropped pawn is lost (-90). P*5f is safe.
  const char* c = "4k4/9/9/4g4/9/9/9/9/4K4 b P 1";
  Expect(c, "P*5e", -90, true);
  Expect(c, "P*5e", -89, false);
  Expect(c, "P*5f", 0, true);

  // D: promotion gain 540 - 90 = 450 with nothing recapturing on 5c.
  const char* d = "4k4/9/9/4P4/9/9/9/9/4K4 b - 1";
  Expect(d, "5d5c+", 450, true);
  Expect(d, "5d5c+", 451, false);
  Expect(d, "5d5c", 0, true);
  Expect(d, "5d5c", 1, false);

  // E: x-ray. R5h x p5e, g5d x R, R5i x g (through the vacated 5h):
  // 90 - 990 + 540 = -360.
  const char* e = "4k4/9/9/4g4/4p4/9/9/4R4/4R3K b - 1";
  Expect(e, "5h5e", 0, false);
  Expect(e, "5h5e", -360, true);
  Expect(e, "5h5e", -359, false);

  // F: white to move, mirrored version of B (frame independence).
  const char* f = "k3r4/9/9/9/4P4/9/9/9/4K4 w - 1";
  Expect(f, "5a5e", 90, true);
  Expect(f, "5a5e", 91, false);

  // G: king cannot capture a defended piece (result must be false).
  const char* g = "4k4/9/9/9/9/9/4g4/4p4/4K4 b - 1";
  Expect(g, "5i5h", -10000, false);

  // H: GenerateWinningCaptures tests.
  {
    // H1: Startpos has no captures.
    ShogiBoard start;
    start.SetStartPos();
    Move caps[8];
    const int n = start.GenerateWinningCaptures(0, 8, caps);
    if (n != 0) {
      std::printf("FAIL H1 startpos caps=%d expected 0\n", n);
      ++failures;
    }
  }
  {
    // H2: MVV-LVA ordering, threshold filtering, and max_branch clamping.
    // Black Rook on 7i attacks hanging White Rook on 7e (990);
    // Black Gold on 3e attacks hanging White Gold on 3d (540, not defended by 7e).
    ShogiBoard pos;
    pos.SetFromSfen("4k4/9/9/6g2/2r3G2/9/9/9/2R5K b - 1");
    Move caps[8];
    int n = pos.GenerateWinningCaptures(180, 2, caps);
    if (n != 2 || caps[0].ToString() != "7i7e" || caps[1].ToString() != "3e3d") {
      std::printf("FAIL H2 MVV-LVA n=%d c0=%s c1=%s\n", n,
                  n > 0 ? caps[0].ToString().c_str() : "-",
                  n > 1 ? caps[1].ToString().c_str() : "-");
      ++failures;
    }
    n = pos.GenerateWinningCaptures(600, 2, caps);
    if (n != 1 || caps[0].ToString() != "7i7e") {
      std::printf("FAIL H2 threshold=600 n=%d\n", n);
      ++failures;
    }
    n = pos.GenerateWinningCaptures(180, 1, caps);
    if (n != 1 || caps[0].ToString() != "7i7e") {
      std::printf("FAIL H2 max_branch=1 n=%d\n", n);
      ++failures;
    }
  }
  {
    // H3: Pinned piece legality (cannot capture off-ray; can capture pinner).
    // White Rook on 5b pins Black Gold on 5g to Black King on 5i.
    // Hanging White Rook on 4f cannot be captured by pinned Gold on 5g.
    ShogiBoard pos;
    pos.SetFromSfen("4k4/4r4/9/9/9/5r3/4G4/9/4K4 b - 1");
    Move caps[8];
    const int n = pos.GenerateWinningCaptures(180, 4, caps);
    if (n != 0) {
      std::printf("FAIL H3 pinned capture should be rejected, got n=%d (%s)\n",
                  n, caps[0].ToString().c_str());
      ++failures;
    }
    // Pin along file where pinned Rook on 5g CAN capture undefended pinner Rook on 5b.
    pos.SetFromSfen("8k/4r4/9/9/9/9/4R4/9/4K4 b - 1");
    const int n2 = pos.GenerateWinningCaptures(180, 4, caps);
    if (n2 != 1 || caps[0].ToString() != "5g5b+") {
      std::printf("FAIL H3 capture pinner n=%d c0=%s\n", n2,
                  n2 > 0 ? caps[0].ToString().c_str() : "-");
      ++failures;
    }
  }
  {
    // H4: Bulk pawn promotion capture across p_[1] (file 8 & 9) for both colors.
    ShogiBoard bpos;
    bpos.SetFromSfen("4k4/9/r8/P8/9/9/9/9/4K4 b - 1");
    Move caps[8];
    int n = bpos.GenerateWinningCaptures(180, 4, caps);
    if (n != 1 || caps[0].ToString() != "9d9c+") {
      std::printf("FAIL H4 black file-9 pawn promo cap n=%d c0=%s\n", n,
                  n > 0 ? caps[0].ToString().c_str() : "-");
      ++failures;
    }
    ShogiBoard wpos;
    wpos.SetFromSfen("4k4/9/9/9/9/p8/R8/9/4K4 w - 1");
    n = wpos.GenerateWinningCaptures(180, 4, caps);
    if (n != 1 || caps[0].ToString() != "9f9g+") {
      std::printf("FAIL H4 white file-9 pawn promo cap n=%d c0=%s\n", n,
                  n > 0 ? caps[0].ToString().c_str() : "-");
      ++failures;
    }
  }
  {
    // H5: Returns 0 when side to move is in check.
    ShogiBoard chk;
    chk.SetFromSfen("4k4/9/9/9/4r4/9/9/4r4/4K4 b - 1");
    Move caps[8];
    const int n = chk.GenerateWinningCaptures(0, 8, caps);
    if (n != 0) {
      std::printf("FAIL H5 in-check should return 0, got %d\n", n);
      ++failures;
    }
  }
  {
    // H6: King can capture undefended piece, cannot capture defended piece.
    ShogiBoard k1;
    k1.SetFromSfen("4k4/9/9/9/9/9/9/4r4/4K4 b - 1");
    // Not in check? Wait: rook on 5h checks king on 5i! Use bishop on 5h instead.
    k1.SetFromSfen("4k4/9/9/9/9/9/9/4b4/4K4 b - 1");
    Move caps[8];
    int n = k1.GenerateWinningCaptures(180, 4, caps);
    if (n != 1 || caps[0].ToString() != "5i5h") {
      std::printf("FAIL H6 undefended king cap n=%d c0=%s\n", n,
                  n > 0 ? caps[0].ToString().c_str() : "-");
      ++failures;
    }
    ShogiBoard k2;
    k2.SetFromSfen("4k4/9/9/9/9/9/4g4/4b4/4K4 b - 1");
    n = k2.GenerateWinningCaptures(180, 4, caps);
    if (n != 0) {
      std::printf("FAIL H6 defended king cap should return 0, got %d\n", n);
      ++failures;
    }
  }

  std::printf("test_see: %s\n", failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
