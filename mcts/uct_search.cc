#include "mcts/uct_search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include "mate/bns.h"
#include "mate/shallow_mate.h"
#include "mcts/nn_diagnostics.h"
#include "mcts/search_repetition.h"

namespace dlshogi_mcts {

using lczero::BLACK;
using lczero::Color;
using lczero::Move;
using lczero::MoveList;
using lczero::ShogiBoard;
using lczero::WHITE;

namespace {

std::mutex g_root_expand_mutex;

void AddVirtualLoss(child_node_t* child, uct_node_t* current) {
  current->move_count.fetch_add(kVirtualLoss, std::memory_order_acq_rel);
  child->move_count.fetch_add(kVirtualLoss, std::memory_order_acq_rel);
}

void SubVirtualLoss(child_node_t* child, uct_node_t* current) {
  current->move_count.fetch_sub(kVirtualLoss, std::memory_order_acq_rel);
  child->move_count.fetch_sub(kVirtualLoss, std::memory_order_acq_rel);
}

float DrawValue(const SearchConfig& cfg, Color color) {
  return color == BLACK ? cfg.draw_value_black : cfg.draw_value_white;
}

// Monty's depth/Q dependent policy softmax temperature (MONTY_NOTES.md 3.6).
float PolicyTemperature(const SearchConfig& cfg, int depth, float q) {
  const float t = std::max(q - cfg.pst_win_threshold, 0.0f) /
                  std::max(1.0f - cfg.pst_win_threshold, 1e-6f);
  const float base = 1.0f - cfg.pst_base +
                     std::pow(std::max(static_cast<float>(depth) - cfg.pst_root, 1e-3f),
                              -cfg.pst_depth);
  return std::max(base + (cfg.pst_win_max - base) * t, 0.05f);
}

// KataGo-style logit score utility: strictly monotonic and anti-symmetric
// (u(1-q) == 1 - u(q)), uncompressing high-Q saturation and leaving headroom
// below proven 1.0 wins.
float RawQToScoreUtility(float q, float w, float scale) {
  if (w <= 0.0f || scale <= 1.0f) return q;
  const float qc = std::clamp(q, 1e-4f, 1.0f - 1e-4f);
  const float logit = std::log(qc / (1.0f - qc));
  const float wide = 1.0f / (1.0f + std::exp(-logit / scale));
  return (1.0f - w) * q + w * wide;
}

// Exact inverse of RawQToScoreUtility for calibrated root cp / resign checks.
float ScoreUtilityToRawQ(float u, float w, float scale) {
  if (w <= 0.0f || scale <= 1.0f) return u;
  if (u <= 0.0f) return 0.0f;
  if (u >= 1.0f) return 1.0f;
  float lo = 1e-4f;
  float hi = 1.0f - 1e-4f;
  for (int it = 0; it < 20; ++it) {
    const float mid = 0.5f * (lo + hi);
    if (RawQToScoreUtility(mid, w, scale) < u) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5f * (lo + hi);
}

float EnteringKingThreat(const ShogiBoard::EnteringKingInfo& info,
                         int win_thresh) {
  if (!info.king_in_camp) return 0.0f;
  const int dp = std::max(0, 10 - info.pieces_in_camp);
  const int ds = std::max(0, win_thresh - info.points);
  return 1.0f / (1.0f + 0.6f * static_cast<float>(dp) +
                 0.9f * static_cast<float>(ds));
}

float ApplyEnteringKingEval(const ShogiBoard& board, float q,
                            ShogiBoard::EnteringKingRule rule, float weight) {
  if (rule == ShogiBoard::EnteringKingRule::kNone || weight <= 0.0f) return q;
  if (!board.KingInEnemyCamp(BLACK) && !board.KingInEnemyCamp(WHITE)) return q;

  const Color us = board.side_to_move();
  const Color them = ~us;
  const auto us_ek = board.ComputeEnteringKingInfo(us);
  const auto them_ek = board.ComputeEnteringKingInfo(them);
  const int us_wt = (rule == ShogiBoard::EnteringKingRule::kCsa24)
                        ? 31
                        : (us == BLACK ? 28 : 27);
  const int them_wt = (rule == ShogiBoard::EnteringKingRule::kCsa24)
                          ? 31
                          : (them == BLACK ? 28 : 27);
  const float delta =
      weight * (EnteringKingThreat(us_ek, us_wt) -
                EnteringKingThreat(them_ek, them_wt));
  const float qc = std::clamp(q, 1e-4f, 1.0f - 1e-4f);
  const float logit = std::log(qc / (1.0f - qc)) + delta;
  float q_adj = 1.0f / (1.0f + std::exp(-logit));

  // Under CSARule24, if both sides are in the 24..30 mutual draw zone with
  // 10+ camp pieces, pull smoothly toward 0.5.
  if (rule == ShogiBoard::EnteringKingRule::kCsa24 && us_ek.king_in_camp &&
      them_ek.king_in_camp && us_ek.pieces_in_camp >= 10 &&
      them_ek.pieces_in_camp >= 10 && us_ek.points >= 24 &&
      them_ek.points >= 24 && us_ek.points < 31 && them_ek.points < 31) {
    q_adj = 0.5f * q_adj + 0.25f;
  }
  return q_adj;
}

}  // namespace

struct visitor_t {
  std::vector<trajectory_t> trajectories;
  float value_win = 0.5f;       // leaf value, perspective of the leaf's side to move
  float terminal_value = 0.5f;  // perspective of the final edge's mover
  visitor_t() { trajectories.reserve(128); }
};

enum class PlayoutStatus {
  kTerminal,
  kEvaluated,
  kDiscarded,
  kPendingEval,
  kPendingExpand,
};

struct PendingLeaf {
  visitor_t visitor;
  ShogiBoard board;
  uct_node_t* node = nullptr;
  child_node_t* parent_edge = nullptr;
  uint64_t key = 0;
};

struct PendingExpand {
  visitor_t visitor;
  ShogiBoard board;
  uct_node_t* node = nullptr;
  child_node_t* parent_edge = nullptr;
  MoveList moves;
  int depth = 1;
};

class UCTSearcher {
 public:
  UCTSearcher(Search* owner, int thread_id)
      : owner_(owner), thread_id_(thread_id), evaluator_(*owner->nets_) {
    logits_.resize(lczero::kMaxLegalMoves);
  }

  void Run() { handle_ = std::thread([this] { ParallelUctSearch(); }); }
  void Join() {
    if (handle_.joinable()) handle_.join();
  }
  void ResetCaches() { evaluator_.Reset(); }

  // Writes policy priors for node->child[i] == moves[i].
  void ComputePriors(const ShogiBoard& board, uct_node_t* node,
                     const MoveList& moves, const child_node_t* parent_edge,
                     int depth);
  void ApplyPriors(const ShogiBoard& board, uct_node_t* node,
                   const MoveList& moves, const child_node_t* parent_edge,
                   int depth, float* logits);

 private:
  void ParallelUctSearch();
  PlayoutStatus UctSearch(ShogiBoard* board, child_node_t* parent,
                          uct_node_t* current, visitor_t& visitor, int depth,
                          PendingLeaf* pending = nullptr,
                          PendingExpand* pending_expand = nullptr);
  unsigned SelectMaxUcbChild(child_node_t* parent, uct_node_t* current);
  std::pair<float, float> WdlToRawQAndMlh(jhbr5::nnue::Wdl wdl) const;
  float PostprocessLeafValue(const ShogiBoard& board, float raw_q,
                             float mlh_slot, float* raw_q_out) const;
  float FinalizeLeafWdl(const ShogiBoard& board, uint64_t key,
                        jhbr5::nnue::Wdl wdl, float* raw_q_out);
  float LeafQSearch(ShogiBoard& board, int depth_left, float alpha, float beta);
  float EvaluateLeaf(ShogiBoard& board, float* raw_q_out = nullptr);
  void UpdateButterfly(const visitor_t& visitor, float leaf_edge_value);

  Search* owner_;
  int thread_id_;
  jhbr5::nnue::Evaluator evaluator_;
  std::vector<float> logits_;
  std::unique_ptr<jhbr2::MateBnsSolver> pv_mate_bns_;
  uint64_t local_evals_ = 0;
  uint64_t local_expansions_ = 0;
  uint64_t local_q_triggers_ = 0;
  uint64_t local_q_evals_ = 0;
  std::thread handle_;
};

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

Search::Search(const jhbr5::nnue::NetworkSet* nets, const SearchConfig& config)
    : config_(config), nets_(nets), eval_cache_(config.eval_cache_mb),
      rng_(config.seed ? config.seed : std::random_device{}()) {
  max_time_sec_.store(config_.max_time, std::memory_order_release);
  const int threads = std::max(1, config_.threads);
  searchers_.reserve(threads);
  for (int t = 0; t < threads; ++t) {
    searchers_.push_back(std::make_unique<UCTSearcher>(this, t));
  }
}

Search::~Search() {
  Stop();
  for (auto& s : searchers_) s->Join();
}

void Search::PrepareForNewGame() {
  Stop();
  for (auto& s : searchers_) s->Join();
  root_ = nullptr;
  tree_.DeallocateTree();
  const int helpers =
      std::clamp(static_cast<int>(searchers_.size()) / 2, 1, 8);
  TreeMemory::ReclaimGC(0, 2000, helpers);
  TreeMemory::FlushThreadDelta();
  tree_reused_ = false;
  root_visits_before_ = 0;
  playout_count_.store(0, std::memory_order_release);
  eval_cache_.Clear();
  butterfly_.Clear();
  for (auto& s : searchers_) s->ResetCaches();
}

void Search::PonderHit(const jhbr2::TimeBudget& budget,
                       Clock::time_point hit_time) {
  {
    std::lock_guard<std::mutex> lock(time_mutex_);
    config_.time_budget = budget;
    config_.max_time = budget.mcts_time_seconds;
    max_time_sec_.store(budget.mcts_time_seconds, std::memory_order_release);
    timer_.Restart(hit_time);
    playout_baseline_.store(playout_count_.load(std::memory_order_acquire),
                            std::memory_order_release);
    time_controller_.Reset(budget, static_cast<int>(searchers_.size()));
    last_time_check_ms_.store(-1000000, std::memory_order_release);
    adaptive_stop_.store(false, std::memory_order_release);
    pondering_.store(false, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> lk(info_mutex_);
    last_info_ms_ = 0;
  }
}

bool Search::IsSearchActive() const {
  if (stop_.load(std::memory_order_acquire)) return false;
  if (tree_full_.load(std::memory_order_acquire)) return false;
  if (config_.max_nodes > 0 &&
      playout_count_.load(std::memory_order_acquire) >= config_.max_nodes) {
    return false;
  }
  if (pondering_.load(std::memory_order_acquire)) {
    return true;
  }
  if (adaptive_stop_.load(std::memory_order_acquire)) return false;
  const float max_time = max_time_sec_.load(std::memory_order_acquire);
  if (max_time > 0.0f &&
      timer_.ElapsedMs() >= static_cast<int>(max_time * 1000.0f)) {
    return false;
  }
  return true;
}

void Search::ExpandRoot() {
  std::lock_guard<std::mutex> lk(g_root_expand_mutex);
  if (!root_->IsExpanded()) {
    MoveList moves = root_board_.GenerateLegalMoves();
    root_->ExpandNode(moves);
    searchers_[0]->ComputePriors(root_board_, root_, moves, nullptr, 1);
    root_->SetExpanded();
    expansions_.fetch_add(1, std::memory_order_relaxed);
  } else if (config_.use_policy_temperature || config_.use_butterfly) {
    // A reused root was expanded at a deeper level: relabel with root
    // temperature / current history (Monty relabel_policy).
    MoveList moves;
    for (int i = 0; i < root_->child_num; ++i) moves.push_back(root_->child[i].move);
    searchers_[0]->ComputePriors(root_board_, root_, moves, nullptr, 1);
  }
  ApplyRootNoise();
}

void Search::ApplyRootNoise() {
  const float eps = config_.dirichlet_epsilon;
  const float alpha = config_.dirichlet_alpha;
  if (eps <= 0.0f || alpha <= 0.0f || !root_ || root_->child_num <= 1) return;
  std::gamma_distribution<float> gamma(alpha, 1.0f);
  std::vector<float> noise(root_->child_num);
  float sum = 0.0f;
  for (float& x : noise) {
    x = gamma(rng_);
    sum += x;
  }
  if (sum <= 0.0f) return;
  float sum_sq = 0.0f;
  float visited_p = 0.0f;
  for (int i = 0; i < root_->child_num; ++i) {
    const float p = (1.0f - eps) * root_->child[i].nnrate + eps * noise[i] / sum;
    root_->child[i].nnrate = p;
    sum_sq += p * p;
    if (root_->child[i].move_count.load(std::memory_order_acquire) > 0) {
      visited_p += p;
    }
  }
  root_->gini_impurity.store(std::clamp(1.0f - sum_sq, 0.0f, 1.0f),
                             std::memory_order_release);
  root_->visited_nnrate.store(std::clamp(visited_p, 0.0f, 1.0f),
                              std::memory_order_release);
}

void Search::RejectRootMates() {
  if (config_.root_mate_depth <= 0 || !root_ || root_->child_num == 0) {
    return;
  }

  jhbr2::shallow_mate::SearchLimits limits;
  limits.stop = &stop_;
  if (config_.time_budget.mode == jhbr2::TimeManagementMode::kOn &&
      config_.time_budget.root_guard_deadline_ms > 0) {
    limits.deadline =
        timer_.start() + std::chrono::milliseconds(
                             config_.time_budget.root_guard_deadline_ms);
  }

  for (int attempt = 0; attempt < root_->child_num; ++attempt) {
    const unsigned idx = SelectBestChild(root_);
    auto& child = root_->child[idx];
    if (child.IsLose() || child.IsWin()) return;

    const auto undo = root_board_.DoMove(child.move);
    const auto probe = jhbr2::shallow_mate::ProbeMateWithin(
        root_board_, config_.root_mate_depth, &limits);
    bool opponent_mates = (probe == jhbr2::shallow_mate::ProbeResult::kMate);
    if (probe == jhbr2::shallow_mate::ProbeResult::kNoMate &&
        config_.root_mate_depth >= 7 &&
        !stop_.load(std::memory_order_acquire)) {
      const auto now = Clock::now();
      if (now < limits.deadline) {
        if (!root_guard_bns_) {
          root_guard_bns_ =
              std::make_unique<jhbr2::MateBnsSolver>(/*tt_mb=*/2, 16000);
          root_guard_bns_->set_move_cache_mb(1);
        }
        const auto bns_deadline =
            std::min(limits.deadline, now + std::chrono::milliseconds(5));
        const Move mate_reply =
            root_guard_bns_->search(root_board_, 16000, bns_deadline);
        if (!mate_reply.is_null() &&
            !jhbr2::MateBnsSolver::IsNoMate(mate_reply)) {
          opponent_mates = true;
        }
      }
    }
    root_board_.UndoMove(child.move, undo);
    if (probe == jhbr2::shallow_mate::ProbeResult::kCancelled) {
      root_guard_cancelled_ = true;
      return;
    }
    if (!opponent_mates) {
      return;
    }
    child.SetWin();
  }
}

jhbr2::RootSearchSnapshot Search::CaptureRootSnapshot() const {
  jhbr2::RootSearchSnapshot snapshot;
  snapshot.elapsed_ms = timer_.ElapsedMs();
  const int total_playouts = playout_count_.load(std::memory_order_acquire);
  const int baseline = playout_baseline_.load(std::memory_order_acquire);
  snapshot.new_playouts = std::max(0, total_playouts - baseline);
  if (!root_ || !root_->IsExpanded() || root_->child_num <= 0) {
    return snapshot;
  }

  snapshot.best_index = static_cast<int>(SelectBestChild(root_));
  int second = -1;
  int second_visits = std::numeric_limits<int>::min();
  float second_prior = -1.0f;
  for (int i = 0; i < root_->child_num; ++i) {
    if (i == snapshot.best_index || root_->child[i].IsWin()) continue;
    const int visits =
        root_->child[i].move_count.load(std::memory_order_acquire);
    if (visits > second_visits ||
        (visits == second_visits && root_->child[i].nnrate > second_prior)) {
      second = i;
      second_visits = visits;
      second_prior = root_->child[i].nnrate;
    }
  }
  snapshot.second_index = second;

  const auto read_child = [](const child_node_t& child,
                             std::int64_t* visits, float* q) {
    *visits =
        std::max(child.move_count.load(std::memory_order_acquire), 0);
    if (child.IsLose()) {
      *q = 1.0f;
    } else if (child.IsWin()) {
      *q = 0.0f;
    } else {
      const float wins = child.win.load(std::memory_order_acquire);
      *q = *visits > 0 ? wins / static_cast<float>(*visits) : 0.5f;
      if (!std::isfinite(*q)) *q = 0.5f;
    }
  };
  read_child(root_->child[snapshot.best_index], &snapshot.best_visits,
             &snapshot.best_q);
  snapshot.best_proven = root_->child[snapshot.best_index].IsLose() ||
                         root_->child[snapshot.best_index].IsWin();
  if (second >= 0) {
    read_child(root_->child[second], &snapshot.second_visits,
               &snapshot.second_q);
  }
  return snapshot;
}

void Search::MaybeManageTime(bool force) {
  if (pondering_.load(std::memory_order_acquire)) return;

  const int elapsed_ms = timer_.ElapsedMs();
  int previous = last_time_check_ms_.load(std::memory_order_relaxed);
  if (!force && elapsed_ms - previous < 20) return;

  std::unique_lock<std::mutex> lock(time_mutex_, std::defer_lock);
  if (force) {
    lock.lock();
  } else if (!lock.try_lock()) {
    return;
  }

  if (pondering_.load(std::memory_order_acquire)) return;
  if (config_.time_budget.mode == jhbr2::TimeManagementMode::kOff ||
      !config_.time_budget.HasAdaptiveDeadline()) {
    return;
  }
  const int current_elapsed_ms = timer_.ElapsedMs();
  previous = last_time_check_ms_.load(std::memory_order_relaxed);
  if (!force && current_elapsed_ms - previous < 20) return;
  last_time_check_ms_.store(current_elapsed_ms, std::memory_order_release);

  const auto decision = time_controller_.Update(CaptureRootSnapshot());
  if (config_.time_budget.mode == jhbr2::TimeManagementMode::kOn &&
      decision.should_stop) {
    adaptive_stop_.store(true, std::memory_order_release);
  }
}

unsigned Search::SelectBestChild(const uct_node_t* node) const {
  return dlshogi_mcts::SelectBestChild(node, config_.lcb_stdevs,
                                       config_.lcb_min_visit_ratio);
}

SearchResult Search::Run(ShogiBoard board, uint64_t starting_pos_key,
                         const std::vector<Move>& moves,
                         Clock::time_point move_start,
                         SearchStartedCallback on_search_started) {
  stop_.store(false, std::memory_order_release);
  adaptive_stop_.store(false, std::memory_order_release);
  tree_full_.store(false, std::memory_order_release);
  playout_count_.store(0, std::memory_order_release);
  playout_baseline_.store(0, std::memory_order_release);
  evals_.store(0, std::memory_order_release);
  expansions_.store(0, std::memory_order_release);
  q_triggers_.store(0, std::memory_order_release);
  q_evals_.store(0, std::memory_order_release);
  pv_mate_calls_.store(0, std::memory_order_release);
  pv_mate_hits_.store(0, std::memory_order_release);
  eval_cache_.ResetStats();
  {
    std::lock_guard<std::mutex> lock(time_mutex_);
    timer_.Restart(move_start);
    max_time_sec_.store(config_.max_time, std::memory_order_release);
    time_controller_.Reset(config_.time_budget,
                           static_cast<int>(searchers_.size()));
    last_time_check_ms_.store(-1000000, std::memory_order_release);
  }
  root_guard_cancelled_ = false;
  last_info_ms_ = 0;
  root_board_ = std::move(board);
  tree_reused_ = tree_.ResetToPosition(starting_pos_key, moves);
  root_ = tree_.GetCurrentHead();
  root_visits_before_ =
      std::max(0, root_->move_count.load(std::memory_order_acquire));

  // Prevent short tree_full aborts when live tree memory approaches
  // TreeMemoryMB:
  //   1) Drain any pending async GC subtrees in parallel.
  //   2) If live reused-subtree occupancy still exceeds 80% of TreeMemoryMB,
  //      prune low-visit fringe subtrees (visits <= 1, 2, 4) to reclaim memory
  //      down to 55% while preserving the deep PV spine and mid-tree nodes.
  //   3) If occupancy still exceeds 80% after pruning, fall back to starting a
  //      fresh tree so the search has full memory headroom.
  const size_t tree_limit_bytes = config_.tree_memory_mb * 1024 * 1024;
  if (tree_limit_bytes > 0) {
    const size_t high_water_bytes = tree_limit_bytes * 80 / 100;
    const size_t target_bytes = tree_limit_bytes * 55 / 100;
    int max_wait_ms = 1000;
    if (config_.time_budget.response_deadline_ms > 0) {
      max_wait_ms = std::min(
          max_wait_ms,
          std::max(50, config_.time_budget.response_deadline_ms / 8));
    }
    const int helpers =
        std::clamp(static_cast<int>(searchers_.size()) / 2, 1, 8);
    const auto reclaim_deadline =
        Clock::now() + std::chrono::milliseconds(max_wait_ms);

    TreeMemory::FlushThreadDelta();
    auto live_bytes = []() -> size_t {
      const ptrdiff_t b = static_cast<ptrdiff_t>(
          TreeMemory::Bytes().load(std::memory_order_relaxed));
      return b > 0 ? static_cast<size_t>(b) : 0;
    };

    if (TreeMemory::HasPendingGC() && live_bytes() > high_water_bytes) {
      TreeMemory::ReclaimGC(target_bytes, max_wait_ms, helpers);
    }

    if (tree_reused_ && root_ && root_->IsExpanded() &&
        live_bytes() > high_water_bytes) {
      static constexpr int kPruneThresholds[] = {1, 2, 4};
      for (int thresh : kPruneThresholds) {
        if (live_bytes() <= target_bytes) break;
        if (Clock::now() >= reclaim_deadline) break;
        PruneSubtreesByVisits(root_, thresh, helpers);
      }
    }

    if (tree_reused_ && live_bytes() > high_water_bytes) {
      tree_.DeallocateTree();
      tree_.ResetToPosition(starting_pos_key, moves);
      root_ = tree_.GetCurrentHead();
      tree_reused_ = false;
      root_visits_before_ = 0;
      const int remaining_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              reclaim_deadline - Clock::now())
              .count());
      if (remaining_ms > 0) {
        TreeMemory::ReclaimGC(target_bytes, remaining_ms, helpers);
      }
    }
  }

  if (on_search_started) on_search_started();

  auto root_legal = root_board_.GenerateLegalMoves();
  if (root_legal.empty()) return BuildResult();
  if (root_legal.size() == 1) {
    SearchResult result;
    result.best_move = root_legal[0];
    result.tree_reused = tree_reused_;
    result.root_visits_before = root_visits_before_;
    result.time_sec = timer_.ElapsedMs() / 1000.0f;
    result.cache = eval_cache_.GetStats();
    result.time_budget = config_.time_budget;
    result.time_decision = time_controller_.decision();
    return result;
  }

  ExpandRoot();
  for (auto& s : searchers_) s->Run();
  for (auto& s : searchers_) s->Join();
  MaybeManageTime(true);
  RejectRootMates();
  MaybeOutputInfo();
  return BuildResult();
}

// ---------------------------------------------------------------------------
// UCTSearcher
// ---------------------------------------------------------------------------

unsigned UCTSearcher::SelectMaxUcbChild(child_node_t* parent,
                                        uct_node_t* current) {
  const auto& cfg = owner_->config_;
  const bool is_root = parent == nullptr;
  PuctParameters params;
  params.c_init = is_root ? cfg.c_init_root : cfg.c_init;
  params.c_base = is_root ? cfg.c_base_root : cfg.c_base;
  params.fpu_reduction =
      is_root ? cfg.c_fpu_reduction_root : cfg.c_fpu_reduction;
  params.fpu_policy_scale =
      is_root ? cfg.fpu_policy_scale_root : cfg.fpu_policy_scale;
  params.gini_scale = is_root ? cfg.gini_scale_root : cfg.gini_scale;
  params.gini_base = is_root ? cfg.gini_base_root : cfg.gini_base;
  params.variance_scale = cfg.cpuct_variance_scale;
  return SelectPuctChild(parent, current, params);
}

float UCTSearcher::PostprocessLeafValue(const ShogiBoard& board, float raw_q,
                                        float mlh_slot,
                                        float* raw_q_out) const {
  const auto& cfg = owner_->config_;
  if (raw_q_out) *raw_q_out = raw_q;
  float q = ApplyEnteringKingEval(
      board, raw_q, cfg.entering_king_rule, cfg.entering_king_eval_weight);
  if (cfg.mlh_weight > 0.0f && mlh_slot < 0.9995f) {
    const float mlh_plies = mlh_slot * 250.0f;
    const float qs = 2.0f * q - 1.0f;
    const float q3 = qs * qs * qs;
    const float m_diff = (cfg.mlh_ref_plies - mlh_plies) / 100.0f;
    const float bonus = std::clamp(cfg.mlh_weight * q3 * m_diff, -0.04f, 0.04f);
    q = std::clamp(q + bonus, 0.0005f, 0.9995f);
  }
  return RawQToScoreUtility(q, cfg.score_utility_weight,
                            cfg.score_utility_scale);
}

std::pair<float, float> UCTSearcher::WdlToRawQAndMlh(
    jhbr5::nnue::Wdl wdl) const {
  const auto& cfg = owner_->config_;
  if (cfg.draw_scale != 0.0f || cfg.draw_quadratic != 0.0f) {
    // Monty "sharpness": inflate the draw share (MONTY_NOTES.md 2.4).
    const float adj = std::max(
        wdl.draw * cfg.draw_scale + wdl.draw * wdl.draw * cfg.draw_quadratic, 0.0f);
    const float sum = wdl.win + wdl.draw + adj + wdl.loss;
    wdl.win /= sum;
    wdl.draw = (wdl.draw + adj) / sum;
    wdl.loss /= sum;
  }
  const float raw_q = wdl.win + 0.5f * wdl.draw;
  // Pack moves_left in [0, 250] plies into [0, 0.999] so 1.0f remains the
  // "no MLH" sentinel inside the existing 64-bit EvalCache entry.
  const float mlh_slot = wdl.moves_left >= 0.0f
                             ? std::clamp(wdl.moves_left / 250.0f, 0.0f, 0.999f)
                             : 1.0f;
  return {raw_q, mlh_slot};
}

float UCTSearcher::FinalizeLeafWdl(const ShogiBoard& board, uint64_t key,
                                   jhbr5::nnue::Wdl wdl, float* raw_q_out) {
  const auto [raw_q, mlh_slot] = WdlToRawQAndMlh(wdl);
  owner_->eval_cache_.Store(key, raw_q, mlh_slot);
  return PostprocessLeafValue(board, raw_q, mlh_slot, raw_q_out);
}

float UCTSearcher::LeafQSearch(ShogiBoard& board, int depth_left, float alpha,
                               float beta) {
  static constexpr uint64_t kStaticEvalSalt = UINT64_C(0x9E3779B97F4A7C15);

  float stand_pat = 0.5f;
  float unused_mlh = 1.0f;
  const uint64_t static_key = board.Hash() ^ kStaticEvalSalt;
  if (!owner_->eval_cache_.Probe(static_key, &stand_pat, &unused_mlh)) {
    const jhbr5::nnue::Wdl wdl = evaluator_.Evaluate(board);
    ++local_evals_;
    ++local_q_evals_;
    stand_pat = WdlToRawQAndMlh(wdl).first;
    owner_->eval_cache_.Store(static_key, stand_pat, 1.0f);
  }

  if (stand_pat >= beta) return beta;
  if (stand_pat > alpha) alpha = stand_pat;
  if (depth_left <= 0) return alpha;

  const auto& cfg = owner_->config_;
  Move caps[8];
  const int max_b = std::clamp(cfg.leaf_q_max_branch, 1, 8);
  // At recursive recapture plies (q_ply >= 1), allow all non-losing recaptures
  // (SEE >= 0) so the defender can always recapture a lower-value attacker.
  const int n = board.GenerateWinningCaptures(/*see_threshold=*/0, max_b, caps);
  for (int i = 0; i < n; ++i) {
    const auto undo = board.DoMove(caps[i]);
    float child_q;
    if (board.InCheck() && !board.HasLegalEvasion()) {
      // Capture delivered checkmate; opponent to move loses.
      child_q = 0.0005f;
    } else {
      child_q = LeafQSearch(board, depth_left - 1, 1.0f - beta, 1.0f - alpha);
    }
    board.UndoMove(caps[i], undo);
    const float score = 1.0f - child_q;
    if (score >= beta) return beta;
    if (score > alpha) alpha = score;
    if (alpha >= 0.9995f) return alpha;
  }
  return alpha;
}

float UCTSearcher::EvaluateLeaf(ShogiBoard& board, float* raw_q_out) {
  float raw_q = 0.5f;
  float mlh_slot = 1.0f;  // 1.0f sentinel == no MLH head in net
  const uint64_t key = board.Hash();
  if (owner_->eval_cache_.Probe(key, &raw_q, &mlh_slot)) {
    return PostprocessLeafValue(board, raw_q, mlh_slot, raw_q_out);
  }
  const jhbr5::nnue::Wdl wdl = evaluator_.Evaluate(board);
  ++local_evals_;

  const auto& cfg = owner_->config_;
  if (cfg.leaf_q_depth <= 0) {
    return FinalizeLeafWdl(board, key, wdl, raw_q_out);
  }

  const auto [stand_pat, leaf_mlh] = WdlToRawQAndMlh(wdl);
  Move caps[8];
  const int max_b = std::clamp(cfg.leaf_q_max_branch, 1, 8);
  const int n =
      board.GenerateWinningCaptures(cfg.leaf_q_see_threshold, max_b, caps);
  if (n == 0) {
    owner_->eval_cache_.Store(key, stand_pat, leaf_mlh);
    return PostprocessLeafValue(board, stand_pat, leaf_mlh, raw_q_out);
  }

  ++local_q_triggers_;
  float alpha = stand_pat;
  constexpr float beta = 1.0f;
  for (int i = 0; i < n; ++i) {
    const auto undo = board.DoMove(caps[i]);
    float child_q;
    if (board.InCheck() && !board.HasLegalEvasion()) {
      child_q = 0.0005f;
    } else {
      child_q =
          LeafQSearch(board, cfg.leaf_q_depth - 1, 1.0f - beta, 1.0f - alpha);
    }
    board.UndoMove(caps[i], undo);
    const float score = 1.0f - child_q;
    if (score > alpha) alpha = score;
    if (alpha >= 0.9995f) break;
  }
  owner_->eval_cache_.Store(key, alpha, leaf_mlh);
  return PostprocessLeafValue(board, alpha, leaf_mlh, raw_q_out);
}

void UCTSearcher::ComputePriors(const ShogiBoard& board, uct_node_t* node,
                                const MoveList& moves,
                                const child_node_t* parent_edge, int depth) {
  if (moves.empty()) return;
  float* logits = logits_.data();
  evaluator_.Policy(board, moves, logits);
  ApplyPriors(board, node, moves, parent_edge, depth, logits);
}

void UCTSearcher::ApplyPriors(const ShogiBoard& board, uct_node_t* node,
                              const MoveList& moves,
                              const child_node_t* parent_edge, int depth,
                              float* logits) {
  const auto& cfg = owner_->config_;
  const int n = moves.size();
  if (n == 0) return;

  if (cfg.use_butterfly) {
    const Color stm = board.side_to_move();
    for (int i = 0; i < n; ++i) {
      logits[i] += owner_->butterfly_.Bonus(stm, moves[i], cfg.butterfly_divisor);
    }
  }

  float temperature = 1.0f;
  if (cfg.use_policy_temperature) {
    float q;
    if (parent_edge) {
      const int visits = std::max(1, parent_edge->move_count.load(std::memory_order_acquire));
      q = parent_edge->win.load(std::memory_order_acquire) / static_cast<float>(visits);
    } else {
      const int visits = node->move_count.load(std::memory_order_acquire);
      q = visits > 0 ? 1.0f - node->win.load(std::memory_order_acquire) / static_cast<float>(visits)
                     : 0.5f;
    }
    temperature = PolicyTemperature(cfg, depth, std::clamp(q, 0.0f, 1.0f));
  }

  float max_logit = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(logits[i])) logits[i] = 0.0f;
    max_logit = std::max(max_logit, logits[i]);
  }
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    logits[i] = std::exp((logits[i] - max_logit) / temperature);
    sum += logits[i];
  }
  const float inv = sum > 0.0f && std::isfinite(sum) ? 1.0f / sum : 0.0f;
  float sum_sq = 0.0f;
  float visited_p = 0.0f;
  for (int i = 0; i < n; ++i) {
    const float p = inv > 0.0f ? logits[i] * inv : 1.0f / static_cast<float>(n);
    node->child[i].nnrate = p;
    sum_sq += p * p;
    if (node->child[i].move_count.load(std::memory_order_acquire) > 0) {
      visited_p += p;
    }
  }
  node->gini_impurity.store(std::clamp(1.0f - sum_sq, 0.0f, 1.0f),
                            std::memory_order_release);
  node->visited_nnrate.store(std::clamp(visited_p, 0.0f, 1.0f),
                             std::memory_order_release);
}

PlayoutStatus UCTSearcher::UctSearch(ShogiBoard* board, child_node_t* parent,
                                     uct_node_t* current, visitor_t& visitor,
                                     int depth, PendingLeaf* pending,
                                     PendingExpand* pending_expand) {
  const auto& cfg = owner_->config_;
  const float parent_draw_value = DrawValue(cfg, ~board->side_to_move());

  if (TryGetProvenEdgeValue(parent, parent_draw_value,
                            &visitor.terminal_value)) {
    return PlayoutStatus::kTerminal;
  }
  if (board->CanDeclareWin(cfg.entering_king_rule)) {
    visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kLoss);
    return PlayoutStatus::kTerminal;
  }

  switch (GetSearchRepetitionResult(*board, parent == nullptr)) {
    case ShogiBoard::RepetitionResult::kLoss:
      visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kWin);
      return PlayoutStatus::kTerminal;
    case ShogiBoard::RepetitionResult::kWin:
      visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kLoss);
      return PlayoutStatus::kTerminal;
    case ShogiBoard::RepetitionResult::kDraw:
      visitor.terminal_value =
          ResolveTerminalEdge(parent, EdgeOutcome::kDraw, parent_draw_value);
      return PlayoutStatus::kTerminal;
    case ShogiBoard::RepetitionResult::kNone:
      break;
  }

  if (board->ply() > cfg.max_moves_to_draw) {
    const EdgeOutcome outcome = board->GenerateLegalMoves().empty()
                                    ? EdgeOutcome::kWin
                                    : EdgeOutcome::kDraw;
    visitor.terminal_value =
        ResolveTerminalEdge(parent, outcome, parent_draw_value);
    return PlayoutStatus::kTerminal;
  }

  // First visit: terminal detection and value evaluation.
  if (!current->IsEvaled()) {
    if (current->TryClaimEval()) {
      if (cfg.leaf_mate_depth > 0 &&
          jhbr2::shallow_mate::HasMateWithin(*board, cfg.leaf_mate_depth)) {
        current->SetEvaled();
        visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kLoss);
        return PlayoutStatus::kTerminal;
      }
      const bool has_move = board->InCheck()
                                ? !board->GenerateEvasionMoves().empty()
                                : !board->GenerateLegalMoves().empty();
      if (!has_move) {
        current->child_num = 0;
        current->SetExpanded();
        visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kWin);
        return PlayoutStatus::kTerminal;
      }
      if (pending) {
        float raw_q = 0.5f;
        float mlh_slot = 1.0f;
        const uint64_t key = board->Hash();
        if (owner_->eval_cache_.Probe(key, &raw_q, &mlh_slot)) {
          visitor.value_win =
              PostprocessLeafValue(*board, raw_q, mlh_slot, &raw_q);
          if (cfg.winning_leaf_mate_depth > cfg.leaf_mate_depth &&
              raw_q >= cfg.winning_leaf_mate_q &&
              jhbr2::shallow_mate::HasMateWithin(*board,
                                                 cfg.winning_leaf_mate_depth)) {
            current->SetEvaled();
            visitor.terminal_value =
                ResolveTerminalEdge(parent, EdgeOutcome::kLoss);
            return PlayoutStatus::kTerminal;
          }
          current->SetEvaled();
          return PlayoutStatus::kEvaluated;
        }
        pending->board = *board;
        pending->node = current;
        pending->parent_edge = parent;
        pending->key = key;
        return PlayoutStatus::kPendingEval;
      }
      float raw_q = 0.5f;
      visitor.value_win = EvaluateLeaf(*board, &raw_q);
      if (cfg.winning_leaf_mate_depth > cfg.leaf_mate_depth &&
          raw_q >= cfg.winning_leaf_mate_q &&
          jhbr2::shallow_mate::HasMateWithin(*board,
                                             cfg.winning_leaf_mate_depth)) {
        current->SetEvaled();
        visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kLoss);
        return PlayoutStatus::kTerminal;
      }
      current->SetEvaled();
      return PlayoutStatus::kEvaluated;
    } else if (!current->IsEvaled()) {
      return PlayoutStatus::kDiscarded;
    }
  }

  // Second visit: move generation and policy priors, then keep descending.
  if (!current->IsExpanded()) {
    if (current->TryClaimExpand()) {
      MoveList moves = board->GenerateLegalMoves();
      if (moves.empty()) {
        current->child_num = 0;
        current->SetExpanded();
      } else if (pending_expand) {
        pending_expand->board = *board;
        pending_expand->node = current;
        pending_expand->parent_edge = parent;
        pending_expand->moves = std::move(moves);
        pending_expand->depth = depth;
        return PlayoutStatus::kPendingExpand;
      } else {
        current->ExpandNode(moves);
        ComputePriors(*board, current, moves, parent, depth);
        current->SetExpanded();
        ++local_expansions_;
      }
    } else if (!current->IsExpanded()) {
      return PlayoutStatus::kDiscarded;
    }
  }

  if (current->child_num == 0) {
    visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kWin);
    return PlayoutStatus::kTerminal;
  }

  // One-shot bounded BNS checkmate search on high-visit internal PV nodes.
  // If the side to move at `current` has a forced mate, mark `parent` losing
  // (SetWin in dlshogi's opponent-result convention) and annotate the winning
  // mate move inside `current` so SelectPuctChild/GetPV propagate it cleanly.
  if (parent && cfg.pv_mate_nodes > 0 && depth <= cfg.pv_mate_max_depth &&
      !parent->IsMateSearched() &&
      parent->move_count.load(std::memory_order_relaxed) >=
          cfg.pv_mate_min_visits &&
      parent->TryClaimMateSearch()) {
    if (!pv_mate_bns_) {
      pv_mate_bns_ = std::make_unique<jhbr2::MateBnsSolver>(
          /*tt_mb=*/1, static_cast<size_t>(cfg.pv_mate_nodes));
      pv_mate_bns_->set_move_cache_mb(0);
      pv_mate_bns_->set_max_ply(cfg.pv_mate_max_ply);
    }
    owner_->pv_mate_calls_.fetch_add(1, std::memory_order_relaxed);
    const Move mate_move = pv_mate_bns_->search(
        *board, static_cast<size_t>(cfg.pv_mate_nodes));
    if (!mate_move.is_null() && !jhbr2::MateBnsSolver::IsNoMate(mate_move)) {
      owner_->pv_mate_hits_.fetch_add(1, std::memory_order_relaxed);
      if (current->child) {
        for (int i = 0; i < current->child_num; ++i) {
          if (current->child[i].move == mate_move) {
            current->child[i].SetLose();
            break;
          }
        }
      }
      visitor.terminal_value = ResolveTerminalEdge(parent, EdgeOutcome::kLoss);
      return PlayoutStatus::kTerminal;
    }
  }

  const unsigned next = SelectMaxUcbChild(parent, current);
  child_node_t* edge = &current->child[next];
  AddVirtualLoss(edge, current);
  visitor.trajectories.push_back({current, next});
  uct_node_t* next_node = current->child[next].node.GetOrCreate();

  const Move next_move = edge->move;
  const auto undo = board->DoMove(next_move);
  const PlayoutStatus status = UctSearch(board, edge, next_node, visitor,
                                         depth + 1, pending, pending_expand);
  board->UndoMove(next_move, undo);
  return status;
}

void UCTSearcher::UpdateButterfly(const visitor_t& visitor,
                                  float leaf_edge_value) {
  const auto& cfg = owner_->config_;
  const Color root_stm = owner_->root_board_.side_to_move();
  float value = leaf_edge_value;
  const auto& path = visitor.trajectories;
  for (size_t i = path.size(); i-- > 0;) {
    const child_node_t& edge = path[i].parent->child[path[i].child_idx];
    const Color side = (i % 2 == 0) ? root_stm : ~root_stm;
    if (!edge.IsWin() && !edge.IsLose() && !edge.IsDraw()) {
      owner_->butterfly_.Update(side, edge.move, value, cfg.butterfly_reduction);
    }
    value = 1.0f - value;
  }
}

void UCTSearcher::ParallelUctSearch() {
  auto* root = owner_->root_;
  if (!owner_->IsSearchActive() || !root) return;

  ShogiBoard board = owner_->root_board_;
  visitor_t visitor;
  const size_t tree_limit_bytes = owner_->config_.tree_memory_mb * 1024 * 1024;
  const int playout_batch = owner_->config_.max_nodes >= 10000 ? 16 : 1;
  int local_playouts = 0;
  int iterations = 0;
  local_evals_ = 0;
  local_expansions_ = 0;
  local_q_triggers_ = 0;
  local_q_evals_ = 0;

  auto flush_stats = [&]() {
    if (local_playouts > 0) {
      owner_->playout_count_.fetch_add(local_playouts,
                                       std::memory_order_relaxed);
      local_playouts = 0;
    }
    if (local_evals_ > 0) {
      owner_->evals_.fetch_add(local_evals_, std::memory_order_relaxed);
      local_evals_ = 0;
    }
    if (local_expansions_ > 0) {
      owner_->expansions_.fetch_add(local_expansions_,
                                    std::memory_order_relaxed);
      local_expansions_ = 0;
    }
    if (local_q_triggers_ > 0) {
      owner_->q_triggers_.fetch_add(local_q_triggers_,
                                    std::memory_order_relaxed);
      local_q_triggers_ = 0;
    }
    if (local_q_evals_ > 0) {
      owner_->q_evals_.fetch_add(local_q_evals_, std::memory_order_relaxed);
      local_q_evals_ = 0;
    }
  };

  auto unwind = [](const std::vector<trajectory_t>& path) {
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      SubVirtualLoss(&it->parent->child[it->child_idx], it->parent);
    }
  };

  auto periodic_housekeeping = [&]() {
    if ((++iterations & 63) == 0) {
      flush_stats();
      const ptrdiff_t used_bytes = static_cast<ptrdiff_t>(
          TreeMemory::Bytes().load(std::memory_order_relaxed));
      if (tree_limit_bytes > 0 &&
          used_bytes > static_cast<ptrdiff_t>(tree_limit_bytes)) {
        if (TreeMemory::HasPendingGC()) {
          TreeMemory::ReclaimGC(tree_limit_bytes * 7 / 8, 50, 1);
        } else {
          owner_->tree_full_.store(true, std::memory_order_release);
        }
      }
      owner_->MaybeOutputInfo();
      owner_->MaybeManageTime();
    }
  };

  const int eval_batch_size = std::clamp(owner_->config_.eval_batch_size, 1, 32);
  if (eval_batch_size == 1) {
    while (owner_->IsSearchActive()) {
      visitor.trajectories.clear();
      visitor.value_win = 0.5f;
      visitor.terminal_value = 0.5f;

      const PlayoutStatus status = UctSearch(&board, nullptr, root, visitor, 1);
      if (status == PlayoutStatus::kDiscarded) {
        unwind(visitor.trajectories);
        continue;
      }
      if (++local_playouts >= playout_batch) {
        owner_->playout_count_.fetch_add(local_playouts,
                                         std::memory_order_relaxed);
        local_playouts = 0;
      }

      // Value for the player who traversed the last edge.
      const float edge_value = status == PlayoutStatus::kTerminal
                                   ? visitor.terminal_value
                                   : 1.0f - visitor.value_win;
      if (!BackupTrajectory(visitor.trajectories, edge_value)) {
        unwind(visitor.trajectories);
        owner_->Stop();
        break;
      }
      if (owner_->config_.use_butterfly) UpdateButterfly(visitor, edge_value);
      periodic_housekeeping();
    }
  } else {
    const auto& cfg = owner_->config_;
    const bool use_batched_policy = owner_->nets_->policy.is_deep_trunk();
    std::vector<PendingLeaf> batch(static_cast<size_t>(eval_batch_size));
    std::vector<ShogiBoard> batch_boards(static_cast<size_t>(eval_batch_size));
    std::vector<jhbr5::nnue::Wdl> batch_wdls(static_cast<size_t>(eval_batch_size));
    std::vector<PendingExpand> exp_batch(
        use_batched_policy ? static_cast<size_t>(eval_batch_size) : 0);
    std::vector<ShogiBoard> exp_boards(
        use_batched_policy ? static_cast<size_t>(eval_batch_size) : 0);
    std::vector<MoveList> exp_moves(
        use_batched_policy ? static_cast<size_t>(eval_batch_size) : 0);
    std::vector<float> exp_logits_buf(
        use_batched_policy
            ? static_cast<size_t>(eval_batch_size) * lczero::kMaxLegalMoves
            : 0);
    std::vector<float*> exp_logits_ptrs(
        use_batched_policy ? static_cast<size_t>(eval_batch_size) : 0);
    for (int i = 0; use_batched_policy && i < eval_batch_size; ++i) {
      exp_logits_ptrs[static_cast<size_t>(i)] =
          exp_logits_buf.data() + static_cast<size_t>(i) * lczero::kMaxLegalMoves;
    }

    const int max_attempts = eval_batch_size * 4;
    bool fatal_stop = false;

    auto abort_pending = [&](int eval_n, int exp_n) {
      for (int k = 0; k < eval_n; ++k) {
        if (batch[static_cast<size_t>(k)].node) {
          batch[static_cast<size_t>(k)].node->AbortEval();
        }
        unwind(batch[static_cast<size_t>(k)].visitor.trajectories);
      }
      for (int k = 0; k < exp_n; ++k) {
        exp_batch[static_cast<size_t>(k)].node->AbortExpand();
        unwind(exp_batch[static_cast<size_t>(k)].visitor.trajectories);
      }
    };

    while (!fatal_stop && owner_->IsSearchActive()) {
      // Dynamic batch ramp-up: keep early root skeleton clean (low virtual loss)
      // and scale up to full eval_batch_size once the tree has >= 16*B visits.
      const int root_visits = root->move_count.load(std::memory_order_relaxed);
      const int eff_batch = std::clamp(root_visits / 16, 1, eval_batch_size);
      int batch_n = 0;
      int exp_n = 0;
      int discards = 0;
      for (int attempt = 0;
           attempt < max_attempts && (batch_n + exp_n) < eff_batch &&
           owner_->IsSearchActive();
           ++attempt) {
        PendingLeaf& slot = batch[static_cast<size_t>(batch_n)];
        slot.visitor.trajectories.clear();
        slot.visitor.value_win = 0.5f;
        slot.visitor.terminal_value = 0.5f;
        slot.node = nullptr;
        slot.parent_edge = nullptr;
        slot.key = 0;
        PendingExpand* exp_slot =
            use_batched_policy ? &exp_batch[static_cast<size_t>(exp_n)] : nullptr;

        const PlayoutStatus status =
            UctSearch(&board, nullptr, root, slot.visitor, 1, &slot, exp_slot);
        if (status == PlayoutStatus::kPendingEval) {
          batch_boards[static_cast<size_t>(batch_n)] = slot.board;
          ++batch_n;
          continue;
        }
        if (status == PlayoutStatus::kPendingExpand) {
          exp_slot->visitor.trajectories.swap(slot.visitor.trajectories);
          exp_boards[static_cast<size_t>(exp_n)] = exp_slot->board;
          exp_moves[static_cast<size_t>(exp_n)] = std::move(exp_slot->moves);
          ++exp_n;
          continue;
        }
        if (status == PlayoutStatus::kDiscarded) {
          unwind(slot.visitor.trajectories);
          if (++discards >= eval_batch_size && (batch_n + exp_n) > 0) break;
          continue;
        }
        if (++local_playouts >= playout_batch) {
          owner_->playout_count_.fetch_add(local_playouts,
                                           std::memory_order_relaxed);
          local_playouts = 0;
        }
        const float edge_value = status == PlayoutStatus::kTerminal
                                     ? slot.visitor.terminal_value
                                     : 1.0f - slot.visitor.value_win;
        if (!BackupTrajectory(slot.visitor.trajectories, edge_value)) {
          unwind(slot.visitor.trajectories);
          abort_pending(batch_n, exp_n);
          batch_n = 0;
          exp_n = 0;
          owner_->Stop();
          fatal_stop = true;
          break;
        }
        if (cfg.use_butterfly) UpdateButterfly(slot.visitor, edge_value);
        periodic_housekeeping();
      }

      // Batched MB4 policy evaluation (512-bit SME SMOPA), then immediately
      // advance each expanded trajectory into its first child eval.
      if (!fatal_stop && exp_n > 0) {
        evaluator_.PolicyBatch(exp_boards.data(), exp_moves.data(), exp_n,
                               exp_logits_ptrs.data());
        for (int i = 0; i < exp_n; ++i) {
          PendingExpand& ex = exp_batch[static_cast<size_t>(i)];
          const MoveList& moves = exp_moves[static_cast<size_t>(i)];
          ex.node->ExpandNode(moves);
          ApplyPriors(ex.board, ex.node, moves, ex.parent_edge, ex.depth,
                      exp_logits_ptrs[static_cast<size_t>(i)]);
          ex.node->SetExpanded();
          ++local_expansions_;
        }
        for (int i = 0; i < exp_n; ++i) {
          PendingExpand& ex = exp_batch[static_cast<size_t>(i)];
          if (fatal_stop) {
            unwind(ex.visitor.trajectories);
            continue;
          }
          PendingLeaf& slot = batch[static_cast<size_t>(batch_n)];
          slot.visitor.trajectories.swap(ex.visitor.trajectories);
          slot.visitor.value_win = 0.5f;
          slot.visitor.terminal_value = 0.5f;
          slot.node = nullptr;
          slot.parent_edge = nullptr;
          slot.key = 0;
          const PlayoutStatus status = UctSearch(
              &ex.board, ex.parent_edge, ex.node, slot.visitor, ex.depth,
              &slot, nullptr);
          if (status == PlayoutStatus::kPendingEval) {
            batch_boards[static_cast<size_t>(batch_n)] = slot.board;
            ++batch_n;
            continue;
          }
          if (status == PlayoutStatus::kDiscarded) {
            unwind(slot.visitor.trajectories);
            continue;
          }
          if (++local_playouts >= playout_batch) {
            owner_->playout_count_.fetch_add(local_playouts,
                                             std::memory_order_relaxed);
            local_playouts = 0;
          }
          const float edge_value = status == PlayoutStatus::kTerminal
                                       ? slot.visitor.terminal_value
                                       : 1.0f - slot.visitor.value_win;
          if (!BackupTrajectory(slot.visitor.trajectories, edge_value)) {
            unwind(slot.visitor.trajectories);
            for (int k = 0; k < batch_n; ++k) {
              if (batch[static_cast<size_t>(k)].node) {
                batch[static_cast<size_t>(k)].node->AbortEval();
              }
              unwind(batch[static_cast<size_t>(k)].visitor.trajectories);
            }
            batch_n = 0;
            owner_->Stop();
            fatal_stop = true;
            continue;
          }
          if (cfg.use_butterfly) UpdateButterfly(slot.visitor, edge_value);
          periodic_housekeeping();
        }
      }

      if (!fatal_stop && batch_n > 0) {
        evaluator_.EvaluateBatch(batch_boards.data(), batch_n,
                                 batch_wdls.data());
        local_evals_ += static_cast<uint64_t>(batch_n);
        for (int i = 0; i < batch_n; ++i) {
          PendingLeaf& slot = batch[static_cast<size_t>(i)];
          if (slot.node) slot.node->SetEvaled();
          float raw_q = 0.5f;
          const float value_win = FinalizeLeafWdl(
              slot.board, slot.key, batch_wdls[static_cast<size_t>(i)], &raw_q);
          float edge_value = 1.0f - value_win;
          if (cfg.winning_leaf_mate_depth > cfg.leaf_mate_depth &&
              raw_q >= cfg.winning_leaf_mate_q &&
              jhbr2::shallow_mate::HasMateWithin(slot.board,
                                                 cfg.winning_leaf_mate_depth)) {
            edge_value =
                ResolveTerminalEdge(slot.parent_edge, EdgeOutcome::kLoss);
          }
          if (++local_playouts >= playout_batch) {
            owner_->playout_count_.fetch_add(local_playouts,
                                             std::memory_order_relaxed);
            local_playouts = 0;
          }
          if (!BackupTrajectory(slot.visitor.trajectories, edge_value)) {
            for (int k = i; k < batch_n; ++k) {
              if (k > i && batch[static_cast<size_t>(k)].node) {
                batch[static_cast<size_t>(k)].node->AbortEval();
              }
              unwind(batch[static_cast<size_t>(k)].visitor.trajectories);
            }
            owner_->Stop();
            fatal_stop = true;
            break;
          }
          if (cfg.use_butterfly) UpdateButterfly(slot.visitor, edge_value);
          periodic_housekeeping();
        }
      }
    }
  }
  flush_stats();
  TreeMemory::FlushThreadDelta();
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

int Search::QToCentipawns(float win_rate) const {
  if (!std::isfinite(win_rate)) {
    std::ostringstream details;
    details << "backend=mcts reason=\"non-finite root win rate\""
            << " win_rate=" << win_rate;
    jhbr2::nn_diagnostics::LogOnce("cp_conversion", details.str());
    return 0;
  }
  win_rate = ScoreUtilityToRawQ(win_rate, config_.score_utility_weight,
                                config_.score_utility_scale);
  win_rate = std::clamp(win_rate, 0.001f, 0.999f);
  return static_cast<int>(-std::log(1.0f / win_rate - 1.0f) * 756.0f);
}

std::vector<Move> Search::GetPV() const {
  std::vector<Move> pv;
  const uct_node_t* node = root_;
  while (node && node->IsExpanded() && node->child_num > 0 && node->child) {
    const unsigned idx = SelectBestChild(node);
    if (node->child[idx].move_count.load(std::memory_order_acquire) <= 0 &&
        !node->child[idx].IsLose()) {
      break;
    }
    pv.push_back(node->child[idx].move);
    node = node->child[idx].node.get();
    if (pv.size() > 256) break;
  }
  return pv;
}

void Search::MaybeOutputInfo() {
  if (!config_.info_callback) return;
  const int elapsed = timer_.ElapsedMs();
  std::lock_guard<std::mutex> lk(info_mutex_);
  if (elapsed - last_info_ms_ < config_.info_interval_ms) {
    return;
  }
  last_info_ms_ = elapsed;
  const int nodes = playout_count_.load(std::memory_order_acquire);
  SearchInfo info;
  info.nodes = nodes;
  info.time_ms = elapsed;
  info.nps = elapsed > 0 ? static_cast<int>(nodes * 1000LL / elapsed) : 0;
  info.pv = GetPV();
  info.depth = static_cast<int>(info.pv.size());
  info.cache = eval_cache_.GetStats();
  if (root_ && root_->child_num > 0) {
    const unsigned best = SelectBestChild(root_);
    const auto& ch = root_->child[best];
    const int n = ch.move_count.load(std::memory_order_acquire);
    const float wp = ch.IsLose() ? 1.0f
                     : ch.IsWin() ? 0.0f
                     : n > 0 ? ch.win.load(std::memory_order_acquire) / n
                             : 0.5f;
    info.score_cp = QToCentipawns(wp);
  }
  config_.info_callback(info);
}

SearchResult Search::BuildResult() const {
  SearchResult result;
  result.tree_reused = tree_reused_;
  result.root_visits_before = root_visits_before_;
  result.nodes = playout_count_.load(std::memory_order_acquire);
  result.time_sec = timer_.ElapsedMs() / 1000.0f;
  result.nps = result.time_sec > 0.001f ? result.nodes / result.time_sec : 0.0f;
  result.evals = evals_.load(std::memory_order_acquire);
  result.expansions = expansions_.load(std::memory_order_acquire);
  result.q_triggers = q_triggers_.load(std::memory_order_acquire);
  result.q_evals = q_evals_.load(std::memory_order_acquire);
  result.pv_mate_calls = pv_mate_calls_.load(std::memory_order_acquire);
  result.pv_mate_hits = pv_mate_hits_.load(std::memory_order_acquire);
  result.cache = eval_cache_.GetStats();
  {
    std::lock_guard<std::mutex> lock(time_mutex_);
    result.time_budget = config_.time_budget;
    result.time_decision = time_controller_.decision();
  }
  result.root_guard_cancelled = root_guard_cancelled_;
  if (result.time_decision.reason == jhbr2::TimeStopReason::kNone) {
    const float max_time = max_time_sec_.load(std::memory_order_acquire);
    if (tree_full_.load(std::memory_order_acquire)) {
      result.time_decision.reason = jhbr2::TimeStopReason::kTreeFull;
    } else if (config_.max_nodes > 0 && result.nodes >= config_.max_nodes) {
      result.time_decision.reason = jhbr2::TimeStopReason::kNodeLimit;
    } else if (stop_.load(std::memory_order_acquire)) {
      result.time_decision.reason = jhbr2::TimeStopReason::kExternal;
    } else if (max_time > 0.0f &&
               timer_.ElapsedMs() >= static_cast<int>(max_time * 1000.0f)) {
      result.time_decision.reason =
          result.time_budget.mode == jhbr2::TimeManagementMode::kOn
              ? jhbr2::TimeStopReason::kLatest
              : jhbr2::TimeStopReason::kLegacyLimit;
    }
  }
  if (!root_ || root_->child_num == 0) return result;

  const unsigned best = SelectBestChild(root_);
  const auto& child = root_->child[best];
  result.best_move = child.move;
  const int n = child.move_count.load(std::memory_order_acquire);
  const float wp = child.IsLose() ? 1.0f
                   : child.IsWin() ? 0.0f
                   : n > 0 ? child.win.load(std::memory_order_acquire) / n
                           : 0.5f;
  const float safe_wp = std::isfinite(wp) ? wp : 0.5f;
  if (!std::isfinite(wp)) {
    std::ostringstream details;
    details << "backend=mcts reason=\"non-finite final root win rate\""
            << " visits=" << n << " win="
            << child.win.load(std::memory_order_acquire);
    jhbr2::nn_diagnostics::LogOnce("build_result", details.str());
  }
  const float resign_q =
      ScoreUtilityToRawQ(safe_wp, config_.score_utility_weight,
                         config_.score_utility_scale);
  if (resign_q < config_.resign_threshold) result.best_move = Move();
  result.score_cp = QToCentipawns(safe_wp);
  result.root_q = resign_q;
  result.pv = GetPV();
  result.root_visits.reserve(root_->child_num);
  for (int i = 0; i < root_->child_num; ++i) {
    const auto& c = root_->child[i];
    result.root_visits.emplace_back(c.move, std::max(0, c.move_count.load(std::memory_order_acquire)));
  }
  return result;
}

bool Search::SampleOffPvNode(int min_visits, int max_depth,
                             std::mt19937_64* rng, OffPvSample* out) const {
  if (!root_ || !root_->IsExpanded() || root_->child_num < 2 || !rng || !out) {
    return false;
  }
  const uct_node_t* node = root_;
  out->path.clear();
  out->visits.clear();
  bool took_off_pv = false;
  const int target_depth =
      1 + static_cast<int>((*rng)() % static_cast<uint64_t>(std::max(1, max_depth)));

  for (int d = 0; d < target_depth; ++d) {
    if (!node || !node->IsExpanded() || node->child_num == 0 || !node->child) break;
    const unsigned best_idx = SelectBestChild(node);
    std::vector<int> candidates;
    candidates.reserve(node->child_num);
    for (int i = 0; i < node->child_num; ++i) {
      const auto& ch = node->child[i];
      if (ch.IsWin() || ch.IsLose() || ch.IsDraw()) continue;
      const int v = ch.move_count.load(std::memory_order_acquire);
      if (v < min_visits) continue;
      const uct_node_t* nxt = ch.node.get();
      if (!nxt || !nxt->IsExpanded() || nxt->child_num == 0) continue;
      if (!took_off_pv && static_cast<unsigned>(i) == best_idx) continue;
      candidates.push_back(i);
    }
    if (candidates.empty()) {
      // Allow stepping down PV if we haven't branched off yet, so deeper off-PV
      // branches can still be reached.
      if (!took_off_pv && d + 1 < target_depth) {
        const auto& ch = node->child[best_idx];
        const uct_node_t* nxt = ch.node.get();
        if (nxt && nxt->IsExpanded() && nxt->child_num > 0 &&
            ch.move_count.load(std::memory_order_acquire) >= min_visits) {
          out->path.push_back(ch.move);
          node = nxt;
          continue;
        }
      }
      break;
    }
    const int pick = candidates[static_cast<size_t>((*rng)() % candidates.size())];
    if (static_cast<unsigned>(pick) != best_idx) took_off_pv = true;
    out->path.push_back(node->child[pick].move);
    node = node->child[pick].node.get();
  }

  if (!took_off_pv || out->path.empty() || !node || !node->IsExpanded() ||
      node->child_num == 0) {
    return false;
  }
  const unsigned best = SelectBestChild(node);
  const auto& ch = node->child[best];
  const int n = ch.move_count.load(std::memory_order_acquire);
  if (n <= 0) return false;
  const float q = ch.IsLose() ? 1.0f
                  : ch.IsWin() ? 0.0f
                  : ch.win.load(std::memory_order_acquire) / static_cast<float>(n);
  if (!std::isfinite(q)) return false;
  out->best_move = ch.move;
  out->q = std::clamp(q, 0.0f, 1.0f);
  out->visits.reserve(node->child_num);
  for (int i = 0; i < node->child_num; ++i) {
    const int v = node->child[i].move_count.load(std::memory_order_acquire);
    if (v > 0) out->visits.emplace_back(node->child[i].move, v);
  }
  return !out->visits.empty();
}

}  // namespace dlshogi_mcts
