// End-to-end network tests on deterministic random nets:
//   * scalar vs ISA forward pass bit-identical (value WDL and policy logits)
//   * finny-cached evaluation == from-scratch evaluation along a sequence
//   * WDL is a distribution; outputs are deterministic
//   * regression values for fixed positions and seed
//
//   test_nnue_net <sfen file> [tmpdir]

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "nnue/evaluator.h"
#include "nnue/random_net.h"
#include "nnue/simd.h"
#include "shogi/bitboard.h"
#include "shogi/board.h"

using namespace jhbr5;
using lczero::MoveList;
using lczero::ShogiBoard;

namespace {

int failures = 0;
void Fail(const char* what, const std::string& detail = "") {
  if (failures < 30) std::printf("FAIL %s %s\n", what, detail.c_str());
  ++failures;
}

struct Rng {
  uint64_t s;
  uint64_t Next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
};

bool SameWdl(const nnue::Wdl& a, const nnue::Wdl& b) {
  return a.win == b.win && a.draw == b.draw && a.loss == b.loss;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <sfen file> [tmpdir]\n", argv[0]);
    return 2;
  }
  const std::string tmp = argc > 2 ? argv[2] : "/tmp";
  lczero::ShogiTables::Init();
  nnue::Init();

  const std::string vpath = tmp + "/jhbr5_test_value.nn";
  const std::string ppath = tmp + "/jhbr5_test_policy.nn";
  std::string err;
  if (!nnue::WriteRandomValueNet(vpath, 256, 1, &err) ||
      !nnue::WriteRandomPolicyNet(ppath, 512, true, 1, &err)) {
    std::printf("FAIL write nets: %s\n", err.c_str());
    return 1;
  }
  nnue::NetworkSet nets;
  if (!nets.Load(vpath, ppath, &err)) {
    std::printf("FAIL load nets: %s\n", err.c_str());
    return 1;
  }

  std::vector<ShogiBoard> boards;
  {
    std::ifstream in(argv[1]);
    std::string line;
    while (std::getline(in, line) && boards.size() < 64) {
      const size_t tab = line.find('\t');
      ShogiBoard b;
      if (b.SetFromSfen(tab == std::string::npos ? line : line.substr(0, tab))) boards.push_back(b);
    }
  }
  if (boards.empty()) {
    std::printf("FAIL no positions\n");
    return 1;
  }

  // 1. Scalar vs ISA, fresh scratch each time (so the finny path is a full refresh).
  std::vector<nnue::Wdl> ref_wdl;
  for (const ShogiBoard& b : boards) {
    simd::force_scalar = true;
    nnue::Evaluator es(nets);
    const nnue::Wdl ws = es.Evaluate(b);
    MoveList moves = const_cast<ShogiBoard&>(b).GenerateLegalMoves();
    std::vector<float> ls(moves.size()), lv(moves.size());
    es.Policy(b, moves, ls.data());
    simd::force_scalar = false;
    nnue::Evaluator ev(nets);
    const nnue::Wdl wv = ev.Evaluate(b);
    ev.Policy(b, moves, lv.data());
    if (!SameWdl(ws, wv)) Fail("scalar/isa wdl", b.ToSfen());
    if (std::memcmp(ls.data(), lv.data(), moves.size() * sizeof(float)) != 0) Fail("scalar/isa policy", b.ToSfen());
    const float sum = wv.win + wv.draw + wv.loss;
    if (!(std::fabs(sum - 1.0f) < 1e-5f) || wv.win < 0 || wv.draw < 0 || wv.loss < 0) Fail("wdl distribution", b.ToSfen());
    ref_wdl.push_back(wv);
  }

  // 2. Finny caching along random walks == fresh evaluation at every step.
  {
    nnue::Evaluator cached(nets);
    Rng rng{7};
    int steps = 0;
    for (ShogiBoard b : boards) {
      for (int ply = 0; ply < 12; ++ply) {
        const nnue::Wdl wc = cached.Evaluate(b);
        nnue::Evaluator fresh(nets);
        const nnue::Wdl wf = fresh.Evaluate(b);
        if (!SameWdl(wc, wf)) Fail("finny == scratch", b.ToSfen());
        ++steps;
        MoveList moves = b.GenerateLegalMoves();
        if (moves.empty()) break;
        b.DoMove(moves[static_cast<int>(rng.Next() % moves.size())]);
      }
    }
    std::printf("finny walk: %d evaluations, %.1f A-rows/eval, %.1f B-rows/eval\n", steps,
                static_cast<double>(cached.value().rows_a()) / steps,
                static_cast<double>(cached.value().rows_b()) / steps);
  }

  // 3. Determinism across repeated evaluation with the same scratch.
  {
    nnue::Evaluator ev(nets);
    for (size_t i = 0; i < boards.size(); ++i) {
      ev.Evaluate(boards[i]);
      if (!SameWdl(ev.Evaluate(boards[i]), ref_wdl[i])) Fail("determinism", boards[i].ToSfen());
    }
  }

  // 4. Regression values (seed 1, L1 256/512, first three positions of legal100).
  {
    struct Exp { const char* sfen; float w, d, l; };
    // Filled in from the first validated FS5 (HalfKA + 140 mat/king inputs, L2=32, L3=64) run.
    static const Exp kExpected[] = {
        {"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1", 0.330721f, 0.228289f, 0.440990f},
    };
    nnue::Evaluator ev(nets);
    for (const Exp& e : kExpected) {
      ShogiBoard b;
      b.SetFromSfen(e.sfen);
      const nnue::Wdl w = ev.Evaluate(b);
      std::printf("regression %s -> W %.6f D %.6f L %.6f\n", e.sfen, w.win, w.draw, w.loss);
      if (e.w >= 0 && (std::fabs(w.win - e.w) > 1e-5f || std::fabs(w.draw - e.d) > 1e-5f ||
                       std::fabs(w.loss - e.l) > 1e-5f)) {
        Fail("regression value", e.sfen);
      }
    }
  }

  std::remove(vpath.c_str());
  std::remove(ppath.c_str());

  // 5. FS6 INT8 residual ValueNet + MB4 2-layer PolicyNet + tactical move features.
  {
    const std::string v6 = tmp + "/jhbr5_test_value_fs6.nn";
    const std::string p4 = tmp + "/jhbr5_test_policy_mb4.nn";
    if (!nnue::WriteRandomValueNetFS6(v6, 256, 64, 2, 7, &err, true, true) ||
        !nnue::WriteRandomPolicyNetMB4(p4, 512, 128, 64, true, true, 7, &err)) {
      std::printf("FAIL write fs6/mb4 nets: %s\n", err.c_str());
      return 1;
    }
    nnue::NetworkSet nets6;
    if (!nets6.Load(v6, p4, &err)) {
      std::printf("FAIL load fs6/mb4 nets: %s\n", err.c_str());
      return 1;
    }
    if (!nets6.value.is_int8_trunk() || nets6.value.num_res_blocks() != 2 ||
        !nets6.policy.is_deep_trunk() || !nets6.policy.has_move_feats()) {
      Fail("fs6/mb4 metadata");
    }

    // 5a. Scalar vs ISA bit-exact parity (Value WDL + MLH, Policy Logits + Logit).
    std::vector<nnue::Wdl> ref6;
    for (const ShogiBoard& b : boards) {
      simd::force_scalar = true;
      nnue::Evaluator es(nets6);
      const nnue::Wdl ws = es.Evaluate(b);
      MoveList moves = const_cast<ShogiBoard&>(b).GenerateLegalMoves();
      std::vector<float> ls(moves.size()), lv(moves.size());
      es.Policy(b, moves, ls.data());
      simd::force_scalar = false;
      nnue::Evaluator ev(nets6);
      const nnue::Wdl wv = ev.Evaluate(b);
      ev.Policy(b, moves, lv.data());
      if (!SameWdl(ws, wv) || ws.moves_left != wv.moves_left) {
        Fail("fs6 scalar/isa wdl", b.ToSfen());
      }
      if (std::memcmp(ls.data(), lv.data(), moves.size() * sizeof(float)) != 0) {
        Fail("mb4 scalar/isa policy", b.ToSfen());
      }
      if (!moves.empty()) {
        const float single = ev.policy().Logit(b, moves[0]);
        if (std::fabs(single - lv[0]) > 1e-6f) Fail("mb4 Logit == Logits[0]", b.ToSfen());
      }
      ref6.push_back(wv);
    }

    // 5b. EvaluateBatch == single Evaluate bit-exact across batch sizes 1, 5, 16, 32, all.
    for (int bsz : {1, 5, 16, 32, static_cast<int>(boards.size())}) {
      const int n = std::min(bsz, static_cast<int>(boards.size()));
      std::vector<nnue::Wdl> batch_out(n);
      nnue::Evaluator ev(nets6);
      ev.EvaluateBatch(boards.data(), n, batch_out.data());
      for (int i = 0; i < n; ++i) {
        if (!SameWdl(batch_out[i], ref6[i]) ||
            batch_out[i].moves_left != ref6[i].moves_left) {
          Fail("fs6 EvaluateBatch == Evaluate", boards[i].ToSfen());
        }
      }
    }

    // 5b2. PolicyBatch == single Policy bit-exact across batch sizes 1, 5, 16, 32.
    {
      std::vector<MoveList> all_moves(boards.size());
      std::vector<std::vector<float>> ref_pol(boards.size());
      nnue::Evaluator ev(nets6);
      for (size_t i = 0; i < boards.size(); ++i) {
        all_moves[i] = const_cast<ShogiBoard&>(boards[i]).GenerateLegalMoves();
        ref_pol[i].resize(all_moves[i].size());
        ev.Policy(boards[i], all_moves[i], ref_pol[i].data());
      }
      for (int bsz : {1, 5, 16, 32}) {
        const int n = std::min(bsz, static_cast<int>(boards.size()));
        std::vector<std::vector<float>> out_pol(n);
        std::vector<float*> ptrs(n);
        for (int i = 0; i < n; ++i) {
          out_pol[i].resize(all_moves[i].size());
          ptrs[i] = out_pol[i].data();
        }
        ev.PolicyBatch(boards.data(), all_moves.data(), n, ptrs.data());
        for (int i = 0; i < n; ++i) {
          if (!all_moves[i].empty() &&
              std::memcmp(out_pol[i].data(), ref_pol[i].data(),
                          all_moves[i].size() * sizeof(float)) != 0) {
            Fail("mb4 PolicyBatch == Policy", boards[i].ToSfen());
          }
        }
      }
    }

    // 5c. Finny cache along random walks == fresh evaluation for FS6.
    {
      nnue::Evaluator cached(nets6);
      Rng rng{11};
      for (size_t bi = 0; bi < std::min<size_t>(boards.size(), 16); ++bi) {
        ShogiBoard b = boards[bi];
        for (int ply = 0; ply < 8; ++ply) {
          const nnue::Wdl wc = cached.Evaluate(b);
          nnue::Evaluator fresh(nets6);
          const nnue::Wdl wf = fresh.Evaluate(b);
          if (!SameWdl(wc, wf)) Fail("fs6 finny == scratch", b.ToSfen());
          MoveList moves = b.GenerateLegalMoves();
          if (moves.empty()) break;
          b.DoMove(moves[static_cast<int>(rng.Next() % moves.size())]);
        }
      }
    }

    // 5d. Tactical move-feature bitmask sanity (bishop drop aligning enemy king ray).
    {
      ShogiBoard b;
      // Enemy king on 5a, empty diagonal to 9e, Black has Bishop in hand.
      b.SetFromSfen("4k4/9/9/9/9/9/9/9/4K4 b B 1");
      const lczero::Move drop_9e = lczero::Move::Parse("B*9e");
      const uint32_t mask = nnue::MoveTacticalMask(b, drop_9e);
      if ((mask & (1u << 0)) == 0) Fail("tact bit0 is_drop");
      if ((mask & (1u << 3)) == 0) Fail("tact bit3 gives_check");
      if ((mask & (1u << 18)) == 0) Fail("tact bit18 aligns_enemy_king_ray");
      if ((mask & (1u << 20)) == 0) Fail("tact bit20 drop_major");
    }

    std::remove(v6.c_str());
    std::remove(p4.c_str());
  }

  // 6. FS7 81-square Spatial Token-Mixer ValueNet.
  {
    const std::string v7 = tmp + "/jhbr5_test_value_fs7.nn";
    const std::string p5 = tmp + "/jhbr5_test_policy_fs7.nn";
    if (!nnue::WriteRandomValueNetFS7(v7, 256, 64, 48, 3, 64, 19, &err, true, true) ||
        !nnue::WriteRandomPolicyNet(p5, 512, true, 19, &err)) {
      std::printf("FAIL write fs7 net: %s\n", err.c_str());
      return 1;
    }
    nnue::NetworkSet nets7;
    if (!nets7.Load(v7, p5, &err)) {
      std::printf("FAIL load fs7 net: %s\n", err.c_str());
      return 1;
    }
    if (!nets7.value.is_spatial_trunk() || nets7.value.is_int8_trunk() ||
        nets7.value.sp_channels() != 48 || nets7.value.sp_blocks() != 3 ||
        nets7.value.fuse_h() != 64 || !nets7.value.has_l2_skip() ||
        !nets7.value.has_mlh()) {
      Fail("fs7 metadata");
    }

    // 6a. Scalar vs ISA bit-exact parity (WDL + MLH).
    std::vector<nnue::Wdl> ref7;
    for (const ShogiBoard& b : boards) {
      simd::force_scalar = true;
      nnue::Evaluator es(nets7);
      const nnue::Wdl ws = es.Evaluate(b);
      simd::force_scalar = false;
      nnue::Evaluator ev(nets7);
      const nnue::Wdl wv = ev.Evaluate(b);
      if (!SameWdl(ws, wv) || ws.moves_left != wv.moves_left) {
        Fail("fs7 scalar/isa wdl", b.ToSfen());
      }
      const float sum = wv.win + wv.draw + wv.loss;
      if (!(std::fabs(sum - 1.0f) < 1e-5f) || wv.win < 0 || wv.draw < 0 || wv.loss < 0) {
        Fail("fs7 wdl distribution", b.ToSfen());
      }
      ref7.push_back(wv);
    }

    // 6b. EvaluateBatch == single Evaluate bit-exact.
    {
      const int n = std::min(16, static_cast<int>(boards.size()));
      std::vector<nnue::Wdl> batch_out(n);
      nnue::Evaluator ev(nets7);
      ev.EvaluateBatch(boards.data(), n, batch_out.data());
      for (int i = 0; i < n; ++i) {
        if (!SameWdl(batch_out[i], ref7[i]) ||
            batch_out[i].moves_left != ref7[i].moves_left) {
          Fail("fs7 EvaluateBatch == Evaluate", boards[i].ToSfen());
        }
      }
    }

    // 6c. Finny cache along random walks == fresh evaluation for FS7.
    {
      nnue::Evaluator cached(nets7);
      Rng rng{23};
      for (size_t bi = 0; bi < std::min<size_t>(boards.size(), 16); ++bi) {
        ShogiBoard b = boards[bi];
        for (int ply = 0; ply < 8; ++ply) {
          const nnue::Wdl wc = cached.Evaluate(b);
          nnue::Evaluator fresh(nets7);
          const nnue::Wdl wf = fresh.Evaluate(b);
          if (!SameWdl(wc, wf) || wc.moves_left != wf.moves_left) {
            Fail("fs7 finny == scratch", b.ToSfen());
          }
          MoveList moves = b.GenerateLegalMoves();
          if (moves.empty()) break;
          b.DoMove(moves[static_cast<int>(rng.Next() % moves.size())]);
        }
      }
    }

    std::remove(v7.c_str());
    std::remove(p5.c_str());
  }

  std::printf("test_nnue_net backend=%s: %zu positions, %s\n", simd::BackendName(), boards.size(),
              failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
