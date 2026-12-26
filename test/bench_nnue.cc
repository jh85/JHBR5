// NNUE throughput benchmark.
//
//   bench_nnue <sfen file> [--value V.nn --policy P.nn | --l1 N --l1p N] [--walk K] [--secs S]
//
// Without net paths, random nets of the given widths are generated in /tmp.
// "walk" mode plays K random plies from each position, evaluating every one,
// which approximates the locality the finny caches see in MCTS.

#include <chrono>
#include <cstdio>
#include <cstdlib>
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
struct Rng {
  uint64_t s;
  uint64_t Next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
};
using Clock = std::chrono::steady_clock;
double Secs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <sfen file> [--value V --policy P] [--l1 N] [--l1p N] [--walk K] [--secs S]\n", argv[0]);
    return 2;
  }
  std::string vpath, ppath;
  int l1 = 1024, l1p = 4096, walk = 8, batch = 1;
  int l2 = 256, res = 2, h1 = 512, h2 = 256;
  int sp_c = 48, sp_blocks = 3, fuse_h = 128;
  bool fs6 = false, fs7 = false, mb4 = false;
  double secs = 3.0;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--value") && i + 1 < argc) vpath = argv[++i];
    else if (!std::strcmp(argv[i], "--policy") && i + 1 < argc) ppath = argv[++i];
    else if (!std::strcmp(argv[i], "--l1") && i + 1 < argc) l1 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--l1p") && i + 1 < argc) l1p = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--l2") && i + 1 < argc) l2 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--res") && i + 1 < argc) res = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--sp-c") && i + 1 < argc) sp_c = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--sp-blocks") && i + 1 < argc) sp_blocks = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--fuse-h") && i + 1 < argc) fuse_h = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--h1") && i + 1 < argc) h1 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--h2") && i + 1 < argc) h2 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--fs6")) fs6 = true;
    else if (!std::strcmp(argv[i], "--fs7")) fs7 = true;
    else if (!std::strcmp(argv[i], "--mb4")) mb4 = true;
    else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc) batch = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--walk") && i + 1 < argc) walk = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--secs") && i + 1 < argc) secs = std::atof(argv[++i]);
  }
  lczero::ShogiTables::Init();
  nnue::Init();
  std::string err;
  if (vpath.empty()) {
    vpath = "/tmp/jhbr5_bench_value.nn";
    ppath = "/tmp/jhbr5_bench_policy.nn";
    std::printf("generating random nets l1=%d l1p=%d fs6=%d fs7=%d mb4=%d ...\n",
                l1, l1p, fs6 ? 1 : 0, fs7 ? 1 : 0, mb4 ? 1 : 0);
    const bool vok = fs7
        ? nnue::WriteRandomValueNetFS7(vpath, l1, l2 == 256 ? 128 : l2, sp_c, sp_blocks, fuse_h, 1, &err, true, true)
        : (fs6 ? nnue::WriteRandomValueNetFS6(vpath, l1, l2, res, 1, &err, true, true)
               : nnue::WriteRandomValueNet(vpath, l1, 1, &err));
    const bool pok = mb4
        ? nnue::WriteRandomPolicyNetMB4(ppath, l1p, h1, h2, true, true, 1, &err)
        : nnue::WriteRandomPolicyNet(ppath, l1p, true, 1, &err);
    if (!vok || !pok) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
  }
  nnue::NetworkSet nets;
  if (!nets.Load(vpath, ppath, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::printf("backend=%s value l1=%d int8=%d spatial=%d l2=%d res=%d sp_c=%d sp_blk=%d fuse_h=%d policy l1=%d deep=%d h1=%d h2=%d rows=%d batch=%d\n",
              simd::BackendName(), nets.value.l1(), nets.value.is_int8_trunk() ? 1 : 0,
              nets.value.is_spatial_trunk() ? 1 : 0, nets.value.l2(), nets.value.num_res_blocks(),
              nets.value.sp_channels(), nets.value.sp_blocks(), nets.value.fuse_h(),
              nets.policy.l1(), nets.policy.is_deep_trunk() ? 1 : 0, nets.policy.h1(),
              nets.policy.h2(), nets.policy.num_rows(), batch);

  std::vector<ShogiBoard> boards;
  {
    std::ifstream in(argv[1]);
    std::string line;
    while (std::getline(in, line) && boards.size() < 256) {
      const size_t tab = line.find('\t');
      ShogiBoard b;
      if (b.SetFromSfen(tab == std::string::npos ? line : line.substr(0, tab))) boards.push_back(b);
    }
  }
  if (boards.empty()) return 1;

  nnue::Evaluator ev(nets);
  Rng rng{1};
  std::vector<float> logits(lczero::kMaxLegalMoves);

  // Value: random walks (single or batched).
  {
    uint64_t evals = 0;
    double dummy = 0;
    std::vector<ShogiBoard> bbuf;
    std::vector<nnue::Wdl> wbuf(static_cast<size_t>(std::max(batch, 1)));
    bbuf.reserve(static_cast<size_t>(std::max(batch, 1)));
    const auto t0 = Clock::now();
    while (Secs(t0, Clock::now()) < secs) {
      ShogiBoard b = boards[rng.Next() % boards.size()];
      for (int ply = 0; ply <= walk; ++ply) {
        if (batch <= 1) {
          dummy += ev.Evaluate(b).win;
          ++evals;
        } else {
          bbuf.push_back(b);
          if (static_cast<int>(bbuf.size()) == batch) {
            ev.EvaluateBatch(bbuf.data(), batch, wbuf.data());
            for (int k = 0; k < batch; ++k) dummy += wbuf[k].win;
            evals += static_cast<uint64_t>(batch);
            bbuf.clear();
          }
        }
        MoveList moves = b.GenerateLegalMoves();
        if (moves.empty()) break;
        b.DoMove(moves[static_cast<int>(rng.Next() % moves.size())]);
      }
    }
    const double dt = Secs(t0, Clock::now());
    std::printf("value: %.0f evals/s  (%.2f us/eval, %.1f A-rows + %.1f B-rows per eval, walk=%d, batch=%d) [%g]\n",
                evals / dt, 1e6 * dt / evals,
                static_cast<double>(ev.value().rows_a()) / evals,
                static_cast<double>(ev.value().rows_b()) / evals, walk, batch, dummy);
  }
  // Policy: expansions (single or batched).
  {
    uint64_t exps = 0, moves_total = 0;
    double dummy = 0;
    std::vector<ShogiBoard> pboards;
    std::vector<MoveList> pmoves;
    std::vector<float> plogits(static_cast<size_t>(std::max(batch, 1)) * lczero::kMaxLegalMoves);
    std::vector<float*> pptrs(static_cast<size_t>(std::max(batch, 1)));
    for (int k = 0; k < std::max(batch, 1); ++k) {
      pptrs[k] = plogits.data() + static_cast<size_t>(k) * lczero::kMaxLegalMoves;
    }
    const auto t0 = Clock::now();
    while (Secs(t0, Clock::now()) < secs) {
      ShogiBoard b = boards[rng.Next() % boards.size()];
      for (int ply = 0; ply <= walk; ++ply) {
        MoveList moves = b.GenerateLegalMoves();
        if (moves.empty()) break;
        if (batch <= 1) {
          ev.Policy(b, moves, logits.data());
          dummy += logits[0];
          ++exps;
          moves_total += moves.size();
        } else {
          pboards.push_back(b);
          pmoves.push_back(moves);
          moves_total += moves.size();
          if (static_cast<int>(pboards.size()) == batch) {
            ev.PolicyBatch(pboards.data(), pmoves.data(), batch, pptrs.data());
            for (int k = 0; k < batch; ++k) dummy += pptrs[k][0];
            exps += static_cast<uint64_t>(batch);
            pboards.clear();
            pmoves.clear();
          }
        }
        b.DoMove(moves[static_cast<int>(rng.Next() % moves.size())]);
      }
    }
    const double dt = Secs(t0, Clock::now());
    std::printf("policy: %.0f expansions/s (%.2f us/expansion, %.1f legal moves avg, batch=%d) [%g]\n",
                exps / dt, 1e6 * dt / exps, static_cast<double>(moves_total) / exps, batch, dummy);
  }
  return 0;
}
