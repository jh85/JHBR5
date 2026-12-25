// JHBR5 — Monty-style MCTS on JHBR3's dlshogi tree with CPU NNUE evaluation.
//
// One iteration = descend by PUCT, evaluate the leaf synchronously with the
// value network on its first visit, generate moves + policy priors on its
// second visit (docs/DESIGN.md §7), back up immediately. No leaf batching.

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <utility>
#include <vector>

#include "mcts/butterfly.h"
#include "mcts/search_primitives.h"
#include "mcts/uct_node.h"
#include "nnue/eval_cache.h"
#include "nnue/evaluator.h"
#include "usi/time_manager.h"

namespace jhbr2 {
class MateBnsSolver;
}  // namespace jhbr2

namespace dlshogi_mcts {

struct SearchInfo {
  int depth = 0;
  int score_cp = 0;
  int nodes = 0;
  int nps = 0;
  int time_ms = 0;
  std::vector<lczero::Move> pv;
  jhbr5::nnue::EvalCache::Stats cache;
};
using InfoCallback = std::function<void(const SearchInfo&)>;
using SearchStartedCallback = std::function<void()>;

struct SearchConfig {
  // Stage 3 SPSA + equal-time SPRT-validated defaults (+83.8 Elo vs legacy defaults).
  float c_init = 1.171f;
  float c_base = 16903.0f;
  float c_fpu_reduction = 0.300f;
  float c_init_root = 1.273f;
  float c_base_root = 13229.0f;
  float c_fpu_reduction_root = 0.0f;
  // Modern Monty/KataGo dynamic exploration & FPU parameters.
  float gini_scale = 0.466f;
  float gini_base = 0.595f;
  float gini_scale_root = 0.0f;
  float gini_base_root = 1.0f;
  float fpu_policy_scale = 0.022f;
  float fpu_policy_scale_root = 0.0f;
  float draw_value_black = 0.5f;
  float draw_value_white = 0.5f;
  float resign_threshold = 0.01f;
  int max_nodes = 100000000;
  float max_time = 0.0f;
  jhbr2::TimeBudget time_budget;
  int threads = 1;
  // Per-worker leaf evaluation mini-batch size (1 = synchronous MCTS; 16 =
  // batched leaf evaluation for SME / AVX-512 VNNI INT8 GEMM networks).
  int eval_batch_size = 1;
  int max_moves_to_draw = 100000;
  int leaf_mate_depth = 1;
  // Shallow leaf quiescence search for hanging-piece/tactical captures at
  // fresh leaves (eval_batch_size == 1). 0 = disabled.
  int leaf_q_depth = 0;
  int leaf_q_see_threshold = 180;
  int leaf_q_max_branch = 2;
  // Selective deeper leaf mate search when a fresh leaf evaluates heavily
  // winning (raw Q >= winning_leaf_mate_q). 0 = disabled.
  int winning_leaf_mate_depth = 0;
  float winning_leaf_mate_q = 0.90f;

  // High-visit internal PV mate search (dlshogi PV_Mate_Search analogue).
  // When pv_mate_nodes > 0, each edge at depth <= pv_mate_max_depth is probed
  // once via a bounded BNS checkmate search when its visits reach
  // pv_mate_min_visits, marking proven mates directly in the MCTS tree.
  int pv_mate_nodes = 0;
  int pv_mate_min_visits = 128;
  int pv_mate_max_depth = 8;
  int pv_mate_max_ply = 31;

  // Entering-king declaration rule and optional leaf declaration-race shaping.
  lczero::ShogiBoard::EnteringKingRule entering_king_rule =
      lczero::ShogiBoard::EnteringKingRule::kCsa27;
  float entering_king_eval_weight = 0.0f;

  // KataGo-style logit score utility: blends Q with a wider sigmoid
  // (1-w)*Q + w*sigmoid(logit(Q)/scale) to prevent high-Q saturation and keep
  // headroom below proven 1.0 wins. 0 = disabled.
  float score_utility_weight = 0.0f;
  float score_utility_scale = 3.5f;

  // Outcome-variance cpuct narrowing in lopsided positions. 0 = disabled.
  float cpuct_variance_scale = 0.0f;

  // Lower Confidence Bound (LCB) best-child selection to prevent stale reused
  // or draw-inflated visit counts from locking in inferior moves.
  // lcb_stdevs <= 0 falls back to pure visit-count selection.
  float lcb_stdevs = 2.0f;
  float lcb_min_visit_ratio = 0.10f;

  // Lc0-style Moves-Left Head utility shaping (active when loaded ValueNet
  // provides an MLH head and mlh_weight > 0).
  float mlh_weight = 0.0f;
  float mlh_ref_plies = 60.0f;

  // Before returning a move, reject root candidates that let the opponent
  // force mate within this many plies.
  int root_mate_depth = 7;

  size_t eval_cache_mb = 64;
  size_t tree_memory_mb = 4096;

  // Monty extras, off by default until SPRT-tested (docs/DESIGN.md §7.8).
  bool use_butterfly = false;
  int butterfly_divisor = 17179;
  int butterfly_reduction = 8358;
  bool use_policy_temperature = false;
  float pst_root = 0.3349f;
  float pst_depth = 1.5777f;
  float pst_win_threshold = 0.5655f;
  float pst_win_max = 1.6260f;
  float pst_base = 0.0960f;
  float draw_scale = 0.325f;
  float draw_quadratic = 0.0f;

  // Root Dirichlet noise for self-play (datagen); off when epsilon == 0.
  float dirichlet_alpha = 0.0f;
  float dirichlet_epsilon = 0.0f;
  uint64_t seed = 0;  // 0 = nondeterministic

  int info_interval_ms = 1000;
  InfoCallback info_callback = nullptr;
};

struct SearchResult {
  lczero::Move best_move;
  bool tree_reused = false;
  int root_visits_before = 0;
  int nodes = 0;
  float time_sec = 0.0f;
  float nps = 0.0f;
  int score_cp = 0;
  std::vector<lczero::Move> pv;
  uint64_t evals = 0;
  uint64_t expansions = 0;
  uint64_t q_triggers = 0;
  uint64_t q_evals = 0;
  uint64_t pv_mate_calls = 0;
  uint64_t pv_mate_hits = 0;
  // Root children (move, completed visits) in child order, and the best
  // child's Q from the side to move (datagen / RootDistOutput).
  std::vector<std::pair<lczero::Move, int>> root_visits;
  float root_q = 0.5f;
  jhbr5::nnue::EvalCache::Stats cache;
  jhbr2::TimeBudget time_budget;
  jhbr2::AdaptiveTimeDecision time_decision;
  bool root_guard_cancelled = false;
};

class UCTSearcher;

struct OffPvSample {
  std::vector<lczero::Move> path;
  lczero::Move best_move;
  float q = 0.5f;
  std::vector<std::pair<lczero::Move, int>> visits;
};

class Search {
 public:
  using Clock = std::chrono::steady_clock;

  Search(const jhbr5::nnue::NetworkSet* nets, const SearchConfig& config);
  ~Search();

  SearchResult Run(lczero::ShogiBoard board, uint64_t starting_pos_key,
                   const std::vector<lczero::Move>& moves,
                   Clock::time_point move_start = Clock::now(),
                   SearchStartedCallback on_search_started = nullptr);
  // Sample an off-PV internal node (depth 1..max_depth, visits >= min_visits)
  // from the most recent search tree for Stockfish PR #7317 / DAgger hardening.
  bool SampleOffPvNode(int min_visits, int max_depth, std::mt19937_64* rng,
                       OffPvSample* out) const;
  // Called from the acknowledged isready phase. Clears game-specific tree
  // state, the evaluation cache and the history table.
  void PrepareForNewGame();
  void Stop() { stop_.store(true, std::memory_order_release); }
  void SetPonder(bool ponder) {
    pondering_.store(ponder, std::memory_order_release);
  }
  // Seamlessly transition an active `go ponder` search into normal timed play
  // without discarding the live tree or accumulated ponder visits.
  void PonderHit(const jhbr2::TimeBudget& budget,
                 Clock::time_point hit_time = Clock::now());
  void SetMaxTime(float seconds) {
    config_.max_time = seconds;
    max_time_sec_.store(seconds, std::memory_order_release);
  }
  void SetMaxNodes(size_t n) { config_.max_nodes = static_cast<int>(n); }
  void SetTimeBudget(const jhbr2::TimeBudget& budget) {
    config_.time_budget = budget;
    config_.max_time = budget.mcts_time_seconds;
    max_time_sec_.store(budget.mcts_time_seconds, std::memory_order_release);
  }
  const SearchConfig& config() const { return config_; }

 private:
  friend class UCTSearcher;

  bool IsSearchActive() const;
  void ExpandRoot();
  void ApplyRootNoise();
  void RejectRootMates();
  jhbr2::RootSearchSnapshot CaptureRootSnapshot() const;
  void MaybeManageTime(bool force = false);
  unsigned SelectBestChild(const uct_node_t* node) const;
  SearchResult BuildResult() const;
  std::vector<lczero::Move> GetPV() const;
  int QToCentipawns(float win_rate) const;
  void MaybeOutputInfo();

  SearchConfig config_;
  const jhbr5::nnue::NetworkSet* nets_;
  std::vector<std::unique_ptr<UCTSearcher>> searchers_;
  NodeTree tree_;
  jhbr5::nnue::EvalCache eval_cache_;
  ButterflyTable butterfly_;
  std::mt19937_64 rng_;
  lczero::ShogiBoard root_board_;
  uct_node_t* root_ = nullptr;
  bool tree_reused_ = false;
  int root_visits_before_ = 0;
  // Isolate read-mostly stop flags from write-heavy atomic counters so workers
  // do not bounce cache lines on every IsSearchActive() check.
  alignas(64) std::atomic<bool> stop_{false};
  std::atomic<bool> adaptive_stop_{false};
  std::atomic<bool> tree_full_{false};
  std::atomic<bool> pondering_{false};
  std::atomic<float> max_time_sec_{0.0f};
  alignas(64) std::atomic<int> playout_count_{0};
  std::atomic<int> playout_baseline_{0};
  alignas(64) std::atomic<uint64_t> evals_{0};
  std::atomic<uint64_t> expansions_{0};
  std::atomic<uint64_t> q_triggers_{0};
  std::atomic<uint64_t> q_evals_{0};
  std::atomic<uint64_t> pv_mate_calls_{0};
  std::atomic<uint64_t> pv_mate_hits_{0};
  Timer timer_;
  mutable std::mutex time_mutex_;
  jhbr2::AdaptiveTimeController time_controller_;
  std::atomic<int> last_time_check_ms_{-1000000};
  bool root_guard_cancelled_ = false;
  std::unique_ptr<jhbr2::MateBnsSolver> root_guard_bns_;
  mutable std::mutex info_mutex_;
  int last_info_ms_ = 0;
};

}  // namespace dlshogi_mcts
