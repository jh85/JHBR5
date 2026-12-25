// Multi-threaded MCTS search on deterministic random networks:
//   * concurrent search returns legal moves/PVs and reuses the tree
//   * adaptive deadline and external stop are honoured
//   * root mate worker stops MCTS
//   * deferred expansion: fewer expansions than evaluations
//   * single-thread search is deterministic
//   * leaf terminal detection: a mate-in-one is found without the mate solver

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mate/bns.h"
#include "mcts/uct_search.h"
#include "nnue/random_net.h"
#include "shogi/bitboard.h"
#include "shogi/board.h"
#include "shogi/types.h"

namespace {

using dlshogi_mcts::Search;
using dlshogi_mcts::SearchConfig;
using dlshogi_mcts::SearchResult;
using lczero::Move;
using lczero::ShogiBoard;

int failures = 0;
jhbr5::nnue::NetworkSet g_nets;

void Check(const char* name, bool condition) {
  if (!condition) {
    std::printf("  FAIL  %s\n", name);
    ++failures;
  }
}

bool IsLegalMove(ShogiBoard board, Move move) {
  const auto legal = board.GenerateLegalMoves();
  return std::find(legal.begin(), legal.end(), move) != legal.end();
}

bool IsLegalPv(ShogiBoard board, const std::vector<Move>& pv) {
  for (Move move : pv) {
    if (!IsLegalMove(board, move)) return false;
    board.DoMove(move);
  }
  return true;
}

SearchConfig BaseConfig(int threads) {
  SearchConfig config;
  config.threads = threads;
  config.max_time = 0.0f;
  config.leaf_mate_depth = 0;
  config.root_mate_depth = 0;
  config.eval_cache_mb = 4;
  config.info_interval_ms = 0;
  config.info_callback = [](const dlshogi_mcts::SearchInfo&) {};
  return config;
}

void CheckResult(const char* prefix, const SearchResult& result,
                 const ShogiBoard& board, int minimum_nodes) {
  const std::string best_name = std::string(prefix) + " returns a legal move";
  const std::string nodes_name =
      std::string(prefix) + " completes the requested search";
  const std::string cp_name = std::string(prefix) + " returns a bounded CP";
  const std::string pv_name = std::string(prefix) + " returns a legal PV";
  Check(best_name.c_str(),
        !result.best_move.is_null() && IsLegalMove(board, result.best_move));
  Check(nodes_name.c_str(), result.nodes >= minimum_nodes);
  Check(cp_name.c_str(),
        result.score_cp >= -100000 && result.score_cp <= 100000);
  Check(pv_name.c_str(), IsLegalPv(board, result.pv));
}

void TestConcurrentSearchAndReuse() {
  ShogiBoard start;
  start.SetStartPos();
  const uint64_t starting_key = start.Hash();

  SearchConfig config = BaseConfig(8);
  config.max_nodes = 12000;

  Search search(&g_nets, config);
  const SearchResult first = search.Run(start, starting_key, {});
  CheckResult("threaded search", first, start, config.max_nodes);
  Check("first search starts a fresh tree", !first.tree_reused);
  Check("deferred expansion: expansions < evaluations",
        first.expansions > 0 && first.expansions < first.evals + first.cache.hits);
  if (first.best_move.is_null() || !IsLegalMove(start, first.best_move)) return;

  ShogiBoard continued = start;
  continued.DoMove(first.best_move);
  const SearchResult reused =
      search.Run(continued, starting_key, {first.best_move});
  CheckResult("reused threaded search", reused, continued, config.max_nodes);
  Check("continued search reuses the selected subtree", reused.tree_reused);

  search.PrepareForNewGame();
  const SearchResult fresh = search.Run(start, starting_key, {});
  CheckResult("new-game search", fresh, start, config.max_nodes);
  Check("new-game search does not reuse the old tree", !fresh.tree_reused);
  Check("new-game search begins without retained visits",
        fresh.root_visits_before == 0);
}

void TestSingleThreadDeterminism() {
  ShogiBoard start;
  start.SetStartPos();
  SearchConfig config = BaseConfig(1);
  config.max_nodes = 3000;
  std::vector<Move> pv1, pv2;
  int cp1 = 0, cp2 = 0;
  {
    Search search(&g_nets, config);
    const SearchResult r = search.Run(start, start.Hash(), {});
    pv1 = r.pv;
    cp1 = r.score_cp;
  }
  {
    Search search(&g_nets, config);
    const SearchResult r = search.Run(start, start.Hash(), {});
    pv2 = r.pv;
    cp2 = r.score_cp;
  }
  Check("single-thread search is deterministic", pv1 == pv2 && cp1 == cp2 && !pv1.empty());
}

void TestOptionalMontyFeatures() {
  ShogiBoard start;
  start.SetStartPos();
  SearchConfig config = BaseConfig(2);
  config.max_nodes = 2000;
  config.use_butterfly = true;
  config.use_policy_temperature = true;
  config.draw_scale = 1.0f;
  Search search(&g_nets, config);
  const SearchResult r = search.Run(start, start.Hash(), {});
  CheckResult("butterfly+temperature search", r, start, config.max_nodes);
}

void TestTreeMemoryLimitStops() {
  ShogiBoard start;
  start.SetStartPos();
  SearchConfig config = BaseConfig(2);
  config.max_nodes = 1000000;
  config.tree_memory_mb = 1;
  Search search(&g_nets, config);
  const SearchResult r = search.Run(start, start.Hash(), {});
  Check("tree memory limit stops the search early", r.nodes < config.max_nodes);
  Check("tree memory limit is reported",
        r.time_decision.reason == jhbr2::TimeStopReason::kTreeFull);

  // Immediately search after advancing to a non-best child (discarding most of
  // the full tree into async GC). Must reclaim GC instead of aborting in ~64
  // playouts with a spurious immediate tree_full.
  ShogiBoard next = start;
  auto legal = next.GenerateLegalMoves();
  Move picked = legal[0];
  for (int i = 0; i < legal.size(); ++i) {
    if (legal[i] != r.best_move) {
      picked = legal[i];
      break;
    }
  }
  next.DoMove(picked);
  search.SetMaxNodes(400);
  const SearchResult r2 = search.Run(next, start.Hash(), {picked});
  Check("search after tree_full reclaims GC and completes nodes",
        r2.nodes >= 400 &&
            r2.time_decision.reason != jhbr2::TimeStopReason::kTreeFull);
}

void TestRepeatedPvFollowingAvoidsPrematureTreeFull() {
  // Simulate repeated PV-following moves under a tight 1 MB TreeMemoryMB cap.
  // Before the high-water-mark pruning/reset fix, advancing along the PV kept
  // ~90% of the full tree live and caused subsequent moves to immediately hit
  // kTreeFull in tens of playouts.
  ShogiBoard board;
  board.SetStartPos();
  const uint64_t start_key = board.Hash();

  SearchConfig config = BaseConfig(2);
  config.max_nodes = 1000000;
  config.tree_memory_mb = 1;
  Search search(&g_nets, config);

  // First search intentionally fills the 1 MB tree cap.
  const SearchResult first = search.Run(board, start_key, {});
  Check("initial PV-reuse test saturates tight 1 MB tree",
        first.time_decision.reason == jhbr2::TimeStopReason::kTreeFull);
  if (first.best_move.is_null() || !IsLegalMove(board, first.best_move)) return;

  std::vector<Move> history;
  Move next_move = first.best_move;
  search.SetMaxNodes(250);
  bool all_completed = true;
  for (int step = 0; step < 6; ++step) {
    board.DoMove(next_move);
    history.push_back(next_move);
    if (board.GenerateLegalMoves().empty()) break;
    const SearchResult r = search.Run(board, start_key, history);
    if (r.nodes < 250 ||
        r.time_decision.reason == jhbr2::TimeStopReason::kTreeFull ||
        r.best_move.is_null() || !IsLegalMove(board, r.best_move)) {
      all_completed = false;
      break;
    }
    next_move = r.best_move;
  }
  Check("repeated PV-following searches under tight cap avoid premature tree_full",
        all_completed);
}

void TestLeafTerminalDetection() {
  // Black to move, G*5b is mate (white king 5a, black gold 5c... use the
  // classic two-gold mate): king on 5a, black gold on 5c, gold in hand.
  ShogiBoard pos;
  Check("mate position parses", pos.SetFromSfen("4k4/9/4G4/9/9/9/9/9/8K b G 1"));
  SearchConfig config = BaseConfig(1);
  config.max_nodes = 4000;
  Search search(&g_nets, config);
  const SearchResult r = search.Run(pos, pos.Hash(), {});
  Check("search proves mate without the mate solvers",
        !r.best_move.is_null() && r.best_move.ToString() == "G*5b" && r.score_cp > 3000);
}

void TestAdaptiveDeadlineStopsWorkers() {
  ShogiBoard start;
  start.SetStartPos();

  SearchConfig config = BaseConfig(2);
  config.max_nodes = 10000000;

  jhbr2::TimeBudget budget;
  budget.mode = jhbr2::TimeManagementMode::kOn;
  budget.earliest_stop_ms = 80;
  budget.target_stop_ms = 80;
  budget.latest_search_ms = 80;
  budget.response_deadline_ms = 200;
  budget.root_guard_deadline_ms = 200;
  budget.mcts_time_seconds = 0.08f;

  Search search(&g_nets, config);
  search.SetTimeBudget(budget);
  const SearchResult result = search.Run(start, start.Hash(), {});

  Check("adaptive deadline returns a legal move",
        !result.best_move.is_null() &&
            IsLegalMove(start, result.best_move));
  Check("adaptive deadline performs playouts", result.nodes > 0);
  Check("adaptive deadline does not run away",
        result.time_sec >= 0.05f && result.time_sec < 0.5f);
  Check("adaptive deadline reports a timed stop",
        result.time_decision.reason == jhbr2::TimeStopReason::kTargetStable ||
            result.time_decision.reason == jhbr2::TimeStopReason::kLatest);
}

void TestStartedHookKeepsEarlyStop() {
  ShogiBoard start;
  start.SetStartPos();

  SearchConfig config = BaseConfig(2);
  config.max_nodes = 1000000;

  Search search(&g_nets, config);
  int started_calls = 0;
  const SearchResult result = search.Run(
      start, start.Hash(), {}, Search::Clock::now(), [&] {
        ++started_calls;
        search.Stop();
      });

  Check("search-start hook runs exactly once", started_calls == 1);
  Check("search-start hook returns a legal fallback move",
        !result.best_move.is_null() &&
            IsLegalMove(start, result.best_move));
  Check("early helper stop is not erased", result.nodes < config.max_nodes);
  Check("early helper stop is reported",
        result.time_decision.reason == jhbr2::TimeStopReason::kExternal);
}

void TestRootMateWorkerStopsMcts() {
  ShogiBoard mate_position;
  Check("root-mate integration position parses",
        mate_position.SetFromSfen("4k4/9/4G4/9/9/9/9/9/8K b G 1"));
  if (mate_position.GenerateLegalMoves().size() <= 1) {
    Check("root-mate integration position has alternatives", false);
    return;
  }

  SearchConfig config = BaseConfig(2);
  config.max_nodes = 10000000;
  config.max_time = 2.0f;

  Search search(&g_nets, config);
  jhbr2::MateBnsSolver mate_solver(
      /*tt_mb=*/4, std::numeric_limits<size_t>::max());
  mate_solver.set_move_cache_mb(2);
  Move mate_move;
  std::atomic<bool> proved_mate{false};
  std::thread mate_thread;

  const SearchResult result = search.Run(
      mate_position, mate_position.Hash(), {}, Search::Clock::now(), [&] {
        mate_thread = std::thread([&] {
          mate_move = mate_solver.search(
              mate_position, std::numeric_limits<size_t>::max(),
              Search::Clock::now() + std::chrono::seconds(1));
          if (!mate_move.is_null() &&
              !jhbr2::MateBnsSolver::IsNoMate(mate_move)) {
            proved_mate.store(true, std::memory_order_release);
            search.Stop();
          }
        });
      });

  mate_solver.stop();
  if (mate_thread.joinable()) mate_thread.join();
  Check("root mate worker proves the test mate",
        proved_mate.load(std::memory_order_acquire));
  Check("proved root mate stops MCTS before its node cap",
        result.nodes < config.max_nodes);
  Check("mate-stopped MCTS retains a legal fallback",
        !result.best_move.is_null() &&
            IsLegalMove(mate_position, result.best_move));
}

void TestPvMateSearch() {
  // Exact ply-327 trap from gikou2 vs jhbr2: after 7g6h 5i6h+, Black has a
  // forced 15-ply mate (G*1c ...). Even with leaf_mate_depth=0 and
  // root_mate_depth=0 (and random nets), high-visit PV mate search must fire
  // on internal edges and prove the mate inside the MCTS tree.
  ShogiBoard pos;
  Check("pv-mate position parses",
        pos.SetFromSfen(
            "l7l/3s2n1p/p5pk1/2Pp1+R1pP/6P1L/1PS5n/PK1P1+p1N1/2SbP4/LG1N1b3 "
            "b 2P2GR2psg 1"));
  SearchConfig config = BaseConfig(2);
  config.max_nodes = 4000;
  config.pv_mate_nodes = 1500;
  config.pv_mate_min_visits = 32;
  config.pv_mate_max_depth = 8;
  config.pv_mate_max_ply = 31;

  Search search(&g_nets, config);
  const SearchResult r = search.Run(pos, pos.Hash(), {});
  CheckResult("pv-mate search", r, pos, config.max_nodes);
  Check("pv-mate triggers on high-visit internal edges", r.pv_mate_calls > 0);

  // Position where Black has quiet moves that allow White a forced 3-ply mate
  // (G*5h 4i5h 5g5h, invisible to leaf_mate_depth=1 because 4i guards 5h!),
  // plus safe evasions so Black does not resign. With root_mate_depth=0,
  // high-visit PV mate search must fire and prove the 3-ply internal mate.
  ShogiBoard trap;
  Check("pv-mate 3-ply trap parses",
        trap.SetFromSfen("k8/9/9/9/9/4r4/1R2g3P/9/3LKG3 b 2g 1"));
  SearchConfig cfg2 = BaseConfig(1);
  cfg2.max_nodes = 1500;
  cfg2.leaf_mate_depth = 1;
  cfg2.root_mate_depth = 0;
  cfg2.pv_mate_nodes = 1000;
  cfg2.pv_mate_min_visits = 8;
  cfg2.pv_mate_max_depth = 6;
  Search s2(&g_nets, cfg2);
  const SearchResult r2 = s2.Run(trap, trap.Hash(), {});
  Check("pv-mate proves multi-ply internal mate",
        r2.pv_mate_calls > 0 && r2.pv_mate_hits > 0);
  Check("pv-mate 3-ply position returns legal move",
        !r2.best_move.is_null() && IsLegalMove(trap, r2.best_move));
}

void TestBatchedLeafSearch() {
  ShogiBoard start;
  start.SetStartPos();
  SearchConfig config = BaseConfig(4);
  config.max_nodes = 2000;
  config.eval_batch_size = 16;
  Search search(&g_nets, config);
  const SearchResult r = search.Run(start, start.Hash(), {});
  CheckResult("batched leaf search (EvalBatchSize=16)", r, start, config.max_nodes);

  // Verify mate-in-1 detection works cleanly with EvalBatchSize=16 too.
  ShogiBoard mate_pos;
  Check("batched mate position parses",
        mate_pos.SetFromSfen("4k4/9/4G4/9/9/9/9/9/8K b G 1"));
  config.threads = 2;
  config.max_nodes = 4000;
  Search mate_search(&g_nets, config);
  const SearchResult rm = mate_search.Run(mate_pos, mate_pos.Hash(), {});
  Check("batched search proves mate",
        !rm.best_move.is_null() && rm.best_move.ToString() == "G*5b" &&
            rm.score_cp > 3000);
}

void TestPonderHitPreservesVisits() {
  ShogiBoard start;
  start.SetStartPos();

  SearchConfig config = BaseConfig(2);
  config.max_nodes = 10000000;
  Search search(&g_nets, config);
  search.SetPonder(true);

  std::atomic<bool> started{false};
  SearchResult result;
  std::thread worker([&] {
    result = search.Run(start, start.Hash(), {}, Search::Clock::now(),
                        [&] { started.store(true, std::memory_order_release); });
  });

  while (!started.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  // Ponder for 150ms, then send PonderHit with an 80ms real budget.
  std::this_thread::sleep_for(std::chrono::milliseconds(150));

  jhbr2::TimeBudget budget;
  budget.mode = jhbr2::TimeManagementMode::kOn;
  budget.earliest_stop_ms = 80;
  budget.target_stop_ms = 80;
  budget.latest_search_ms = 80;
  budget.response_deadline_ms = 200;
  budget.root_guard_deadline_ms = 200;
  budget.mcts_time_seconds = 0.08f;
  const auto hit_tp = Search::Clock::now();
  search.PonderHit(budget, hit_tp);
  worker.join();
  const auto post_hit_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          Search::Clock::now() - hit_tp)
          .count();

  Check("ponderhit returns legal move",
        !result.best_move.is_null() && IsLegalMove(start, result.best_move));
  Check("ponderhit preserves accumulated ponder visits", result.nodes > 200);
  Check("ponderhit stops on real post-hit budget",
        post_hit_ms >= 50 && post_hit_ms < 600);
}

void TestLeafQSearch() {
  // 1) Quiet position (two bare kings): LeafQDepth=2 triggers 0 times and
  //    produces bit-for-bit identical search output to LeafQDepth=0 on 1T.
  {
    ShogiBoard quiet;
    Check("leaf-q quiet pos parses", quiet.SetFromSfen("k8/9/9/9/9/9/9/9/8K b - 1"));
    const uint64_t hash_before = quiet.Hash();
    const std::string sfen_before = quiet.ToSfen();

    SearchConfig base_cfg = BaseConfig(1);
    base_cfg.max_nodes = 150;
    base_cfg.leaf_q_depth = 0;
    Search base_s(&g_nets, base_cfg);
    const SearchResult r_base = base_s.Run(quiet, quiet.Hash(), {});

    SearchConfig q_cfg = base_cfg;
    q_cfg.leaf_q_depth = 2;
    q_cfg.leaf_q_see_threshold = 180;
    q_cfg.leaf_q_max_branch = 2;
    Search q_s(&g_nets, q_cfg);
    const SearchResult r_q = q_s.Run(quiet, quiet.Hash(), {});

    Check("leaf-q quiet triggers 0 times", r_q.q_triggers == 0 && r_q.q_evals == 0);
    Check("leaf-q quiet matches baseline",
          r_q.best_move == r_base.best_move && r_q.score_cp == r_base.score_cp &&
              r_q.pv == r_base.pv);
    Check("leaf-q quiet preserves board state",
          quiet.Hash() == hash_before && quiet.ToSfen() == sfen_before);
  }

  // 2) Hanging major piece: LeafQSearch triggers, runs extra evals, shifts Q,
  //    and leaves board state intact.
  {
    ShogiBoard hang;
    Check("leaf-q hanging pos parses",
          hang.SetFromSfen("4k4/9/9/9/2r3g2/9/9/9/2R3G1K b - 1"));
    const uint64_t hash_before = hang.Hash();
    const std::string sfen_before = hang.ToSfen();

    SearchConfig base_cfg = BaseConfig(1);
    base_cfg.max_nodes = 200;
    base_cfg.leaf_q_depth = 0;
    Search base_s(&g_nets, base_cfg);
    const SearchResult r_base = base_s.Run(hang, hang.Hash(), {});

    SearchConfig q_cfg = base_cfg;
    q_cfg.leaf_q_depth = 1;
    q_cfg.leaf_q_see_threshold = 180;
    q_cfg.leaf_q_max_branch = 2;
    Search q_s(&g_nets, q_cfg);
    const SearchResult r_q = q_s.Run(hang, hang.Hash(), {});

    Check("leaf-q hanging triggers and evaluates",
          r_q.q_triggers > 0 && r_q.q_evals > 0);
    Check("leaf-q hanging shifts root Q",
          r_q.root_q != r_base.root_q || r_q.score_cp != r_base.score_cp);
    Check("leaf-q hanging returns legal move",
          !r_q.best_move.is_null() && IsLegalMove(hang, r_q.best_move));
    Check("leaf-q hanging preserves board state",
          hang.Hash() == hash_before && hang.ToSfen() == sfen_before);
  }

  // 3) Depth-2 recapture resolution: White Pawn on 5d attacks Black Silver on
  //    5e defended by Black Gold on 5f (SEE = 495 - 90 = +405 >= 180).
  //    Depth 1 stops after PxS; Depth 2 searches Black's GxP recapture (SEE >= 0).
  {
    ShogiBoard recap;
    Check("leaf-q recapture pos parses",
          recap.SetFromSfen("4k4/9/9/4p4/4S4/4G4/9/9/8K b - 1"));
    SearchConfig d1_cfg = BaseConfig(1);
    d1_cfg.max_nodes = 150;
    d1_cfg.leaf_q_depth = 1;
    d1_cfg.leaf_q_see_threshold = 180;
    d1_cfg.leaf_q_max_branch = 2;
    Search d1_s(&g_nets, d1_cfg);
    const SearchResult r_d1 = d1_s.Run(recap, recap.Hash(), {});

    SearchConfig d2_cfg = d1_cfg;
    d2_cfg.leaf_q_depth = 2;
    Search d2_s(&g_nets, d2_cfg);
    const SearchResult r_d2 = d2_s.Run(recap, recap.Hash(), {});

    Check("leaf-q depth-2 executes recapture evals beyond depth-1",
          r_d1.q_triggers > 0 && r_d2.q_triggers > 0 &&
              r_d2.q_evals > r_d1.q_evals);
    Check("leaf-q depth-2 changes eval vs naive depth-1",
          r_d2.root_q != r_d1.root_q || r_d2.score_cp != r_d1.score_cp);
    Check("leaf-q depth-2 returns legal move",
          !r_d2.best_move.is_null() && IsLegalMove(recap, r_d2.best_move));
  }

  // 4) Capture delivering checkmate: Black King 5i surrounded by own pieces
  //    (4i,6i Lances; 4h,6h Pawns; 5h Gold), attacked by White Gold 5g backed
  //    by White Rook 5e. Any quiet Black move lets White play 5g5h# (SEE +540).
  //    With leaf_mate_depth=0 and root_mate_depth=0, LeafQDepth=1 detects the
  //    capture checkmate at depth-1 leaves and plays 5h5g to survive.
  {
    ShogiBoard cap_mate;
    Check("leaf-q capture-mate pos parses",
          cap_mate.SetFromSfen("4k4/9/9/9/4r4/9/P3g4/3PGP3/3LKL3 b - 1"));
    SearchConfig q_cfg = BaseConfig(1);
    q_cfg.max_nodes = 400;
    q_cfg.leaf_mate_depth = 0;
    q_cfg.root_mate_depth = 0;
    q_cfg.leaf_q_depth = 1;
    q_cfg.leaf_q_see_threshold = 180;
    q_cfg.leaf_q_max_branch = 2;
    Search q_s(&g_nets, q_cfg);
    const SearchResult r_q = q_s.Run(cap_mate, cap_mate.Hash(), {});

    Check("leaf-q capture-mate triggers", r_q.q_triggers > 0);
    Check("leaf-q capture-mate avoids blunder and plays 5h5g",
          !r_q.best_move.is_null() && r_q.best_move.ToString() == "5h5g");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string tmp = argc > 1 ? argv[1] : "/tmp";
  lczero::ShogiTables::Init();
  jhbr5::nnue::Init();
  const std::string vpath = tmp + "/jhbr5_search_value.nn";
  const std::string ppath = tmp + "/jhbr5_search_policy.nn";
  std::string err;
  if (!jhbr5::nnue::WriteRandomValueNet(vpath, 256, 3, &err) ||
      !jhbr5::nnue::WriteRandomPolicyNet(ppath, 512, true, 3, &err) ||
      !g_nets.Load(vpath, ppath, &err)) {
    std::printf("FAIL nets: %s\n", err.c_str());
    return 1;
  }
  TestConcurrentSearchAndReuse();
  TestSingleThreadDeterminism();
  TestOptionalMontyFeatures();
  TestTreeMemoryLimitStops();
  TestRepeatedPvFollowingAvoidsPrematureTreeFull();
  TestBatchedLeafSearch();
  TestLeafTerminalDetection();
  TestAdaptiveDeadlineStopsWorkers();
  TestStartedHookKeepsEarlyStop();
  TestRootMateWorkerStopsMcts();
  TestPvMateSearch();
  TestPonderHitPreservesVisits();
  TestLeafQSearch();
  std::remove(vpath.c_str());
  std::remove(ppath.c_str());
  std::printf("\n=== MCTS search (NNUE): %d failed ===\n", failures);
  return failures == 0 ? 0 : 1;
}
