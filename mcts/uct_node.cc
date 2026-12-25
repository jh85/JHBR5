#include "mcts/uct_node.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace dlshogi_mcts {
namespace {

constexpr size_t kChildBytes = sizeof(child_node_t);
constexpr ptrdiff_t kTreeMemFlushThreshold = 32768;

// Buffer per-thread TreeMemory::Bytes() deltas locally so concurrent node
// allocations/expansions do not contend on a single global atomic counter.
struct ThreadTreeMemoryDelta {
  ptrdiff_t pending = 0;
  ~ThreadTreeMemoryDelta() { Flush(); }
  void Add(ptrdiff_t delta) {
    pending += delta;
    if (pending >= kTreeMemFlushThreshold ||
        pending <= -kTreeMemFlushThreshold) {
      Flush();
    }
  }
  void Flush() {
    if (pending != 0) {
      TreeMemory::Bytes().fetch_add(static_cast<size_t>(pending),
                                    std::memory_order_relaxed);
      pending = 0;
    }
  }
};

ThreadTreeMemoryDelta& ThreadDelta() {
  thread_local ThreadTreeMemoryDelta tl_delta;
  return tl_delta;
}

inline void AddTreeMemoryBytes(ptrdiff_t delta) { ThreadDelta().Add(delta); }

inline ptrdiff_t CurrentTreeBytes() {
  return static_cast<ptrdiff_t>(
      TreeMemory::Bytes().load(std::memory_order_relaxed));
}

// Releasing a large discarded branch can otherwise consume the next move's
// time budget. Ownership is transferred here before the new search starts.
// When TreeMemory approaches the configured cap, Search::Run can also call
// ReclaimUntil() to drain queued subtrees in parallel before starting workers.
class NodeGarbageCollector {
 public:
  NodeGarbageCollector() : worker_([this] { Run(); }) {}

  ~NodeGarbageCollector() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    done_cv_.notify_all();
    worker_.join();
  }

  void DeleteLater(std::unique_ptr<uct_node_t> node) {
    if (!node) return;
    // Split one level when detaching a multi-child subtree so a single huge
    // unplayed sibling can be reclaimed across multiple helper threads.
    std::vector<std::unique_ptr<uct_node_t>> chunks;
    if (node->child_num > 1 && node->child) {
      chunks.reserve(static_cast<size_t>(node->child_num));
      for (int i = 0; i < node->child_num; ++i) {
        if (auto c = node->child[i].node.Take()) {
          chunks.push_back(std::move(c));
        }
      }
      node.reset();  // Now a shallow shell; free immediately.
    } else {
      chunks.push_back(std::move(node));
    }
    if (chunks.empty()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto& c : chunks) pending_.push_back(std::move(c));
    }
    ready_.notify_one();
  }

  bool HasPending() {
    std::lock_guard<std::mutex> lock(mutex_);
    return !pending_.empty() || active_workers_ > 0;
  }

  void ReclaimUntil(size_t target_bytes, int max_wait_ms, int max_helpers) {
    TreeMemory::FlushThreadDelta();
    if (CurrentTreeBytes() <= static_cast<ptrdiff_t>(target_bytes)) return;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(std::max(max_wait_ms, 0));

    auto drain_loop = [&]() {
      while (CurrentTreeBytes() > static_cast<ptrdiff_t>(target_bytes)) {
        std::unique_ptr<uct_node_t> node;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          if (!pending_.empty()) {
            node = std::move(pending_.front());
            pending_.pop_front();
            ++active_workers_;
          } else if (active_workers_ > 0) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            done_cv_.wait_until(lock, deadline);
            continue;
          } else {
            break;
          }
        }
        node.reset();
        TreeMemory::FlushThreadDelta();
        {
          std::lock_guard<std::mutex> lock(mutex_);
          --active_workers_;
        }
        done_cv_.notify_all();
        if (std::chrono::steady_clock::now() >= deadline) break;
      }
    };

    size_t queued = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queued = pending_.size();
      if (queued == 0 && active_workers_ == 0) return;
    }

    const int extra_threads =
        (max_helpers > 1 && queued >= 2)
            ? static_cast<int>(std::min<size_t>(
                  static_cast<size_t>(max_helpers - 1), queued - 1))
            : 0;
    std::vector<std::thread> helpers;
    helpers.reserve(static_cast<size_t>(extra_threads));
    for (int i = 0; i < extra_threads; ++i) {
      helpers.emplace_back(drain_loop);
    }
    drain_loop();
    for (auto& t : helpers) t.join();
  }

 private:
  void Run() {
    while (true) {
      std::unique_ptr<uct_node_t> node;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
        if (pending_.empty()) {
          if (stopping_) return;
          continue;
        }
        node = std::move(pending_.front());
        pending_.pop_front();
        ++active_workers_;
      }
      node.reset();
      TreeMemory::FlushThreadDelta();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --active_workers_;
      }
      done_cv_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::condition_variable done_cv_;
  std::deque<std::unique_ptr<uct_node_t>> pending_;
  size_t active_workers_ = 0;
  bool stopping_ = false;
  std::thread worker_;
};

NodeGarbageCollector& GarbageCollector() {
  static NodeGarbageCollector collector;
  return collector;
}

void DeleteSubtreeLater(std::unique_ptr<uct_node_t> node) {
  if (node) GarbageCollector().DeleteLater(std::move(node));
}

}  // namespace

child_node_slot_t::~child_node_slot_t() {
  delete node_.load(std::memory_order_relaxed);
}

uct_node_t* child_node_slot_t::get() const noexcept {
  return node_.load(std::memory_order_acquire);
}

uct_node_t* child_node_slot_t::GetOrCreate() {
  if (uct_node_t* existing = get()) return existing;

  auto candidate = std::make_unique<uct_node_t>();
  uct_node_t* expected = nullptr;
  if (node_.compare_exchange_strong(expected, candidate.get(),
                                    std::memory_order_acq_rel,
                                    std::memory_order_acquire)) {
    return candidate.release();
  }
  return expected;
}

std::unique_ptr<uct_node_t> child_node_slot_t::Take() noexcept {
  return std::unique_ptr<uct_node_t>(
      node_.exchange(nullptr, std::memory_order_acq_rel));
}

std::unique_ptr<uct_node_t> child_node_slot_t::Reset(
    std::unique_ptr<uct_node_t> replacement) noexcept {
  return std::unique_ptr<uct_node_t>(
      node_.exchange(replacement.release(), std::memory_order_acq_rel));
}

std::atomic<size_t>& TreeMemory::Bytes() {
  alignas(64) static std::atomic<size_t> bytes{0};
  return bytes;
}

void TreeMemory::FlushThreadDelta() { ThreadDelta().Flush(); }

bool TreeMemory::HasPendingGC() { return GarbageCollector().HasPending(); }

void TreeMemory::ReclaimGC(size_t target_bytes, int max_wait_ms,
                           int max_helpers) {
  GarbageCollector().ReclaimUntil(target_bytes, max_wait_ms, max_helpers);
}

size_t PruneSubtreesByVisits(uct_node_t* root, int max_visits,
                             int max_helpers) {
  if (!root || !root->IsExpanded() || root->child_num <= 0 || !root->child) {
    return 0;
  }

  std::vector<uct_node_t*> stack;
  stack.reserve(1024);
  stack.push_back(root);

  std::vector<std::unique_ptr<uct_node_t>> detached;
  detached.reserve(1024);

  while (!stack.empty()) {
    uct_node_t* node = stack.back();
    stack.pop_back();
    if (!node || !node->IsExpanded() || node->child_num <= 0 || !node->child) {
      continue;
    }
    for (int i = 0; i < node->child_num; ++i) {
      auto& edge = node->child[i];
      uct_node_t* child = edge.node.get();
      if (!child) continue;
      if (edge.IsWin() || edge.IsLose() || edge.IsDraw()) continue;
      const int visits = edge.move_count.load(std::memory_order_relaxed);
      if (visits <= max_visits) {
        if (auto taken = edge.node.Take()) {
          detached.push_back(std::move(taken));
        }
      } else if (child->IsExpanded() && child->child_num > 0 && child->child) {
        stack.push_back(child);
      }
    }
  }

  const size_t pruned = detached.size();
  if (pruned == 0) return 0;

  const int workers =
      (max_helpers > 1 && pruned >= 64)
          ? std::min<int>(max_helpers, static_cast<int>(pruned / 32))
          : 1;
  if (workers <= 1) {
    detached.clear();
    TreeMemory::FlushThreadDelta();
    return pruned;
  }

  std::atomic<size_t> next_idx{0};
  auto destroy_chunk = [&]() {
    constexpr size_t kChunk = 32;
    while (true) {
      const size_t start = next_idx.fetch_add(kChunk, std::memory_order_relaxed);
      if (start >= pruned) break;
      const size_t end = std::min(start + kChunk, pruned);
      for (size_t i = start; i < end; ++i) {
        detached[i].reset();
      }
    }
    TreeMemory::FlushThreadDelta();
  };

  std::vector<std::thread> helpers;
  helpers.reserve(static_cast<size_t>(workers - 1));
  for (int t = 1; t < workers; ++t) {
    helpers.emplace_back(destroy_chunk);
  }
  destroy_chunk();
  for (auto& t : helpers) t.join();
  return pruned;
}

uct_node_t::uct_node_t() {
  AddTreeMemoryBytes(static_cast<ptrdiff_t>(sizeof(uct_node_t)));
}

uct_node_t::~uct_node_t() {
  AddTreeMemoryBytes(-static_cast<ptrdiff_t>(
      sizeof(uct_node_t) +
      static_cast<size_t>(std::max<int>(child_num, 0)) * kChildBytes));
}

void uct_node_t::ExpandNode(const lczero::ShogiBoard* board) {
  auto moves = const_cast<lczero::ShogiBoard*>(board)->GenerateLegalMoves();
  ExpandNode(moves);
}

void uct_node_t::ExpandNode(const lczero::MoveList& moves) {
  const size_t n = static_cast<size_t>(moves.size());
  child_num = static_cast<short>(n);
  child = std::make_unique<child_node_t[]>(n);
  for (size_t i = 0; i < n; ++i) {
    child[i].move = moves[static_cast<int>(i)];
  }
  AddTreeMemoryBytes(static_cast<ptrdiff_t>(n * kChildBytes));
}

void uct_node_t::CreateSingleChildNode(lczero::Move move) {
  if (child_num > 1) {
    AddTreeMemoryBytes(
        -static_cast<ptrdiff_t>(static_cast<size_t>(child_num - 1) * kChildBytes));
  } else if (child_num == 0) {
    AddTreeMemoryBytes(static_cast<ptrdiff_t>(kChildBytes));
  }
  child_num = 1;
  child = std::make_unique<child_node_t[]>(1);
  child[0].move = move;
}

uct_node_t* uct_node_t::ReleaseChildrenExceptOne(lczero::Move move) {
  if (child_num <= 0 || !child) {
    CreateSingleChildNode(move);
    return child[0].node.GetOrCreate();
  }

  if (child_num == 1 && child[0].move == move) {
    return child[0].node.GetOrCreate();
  }

  for (int i = 0; i < child_num; ++i) {
    if (child[i].move == move) {
      uct_node_t* selected = child[i].node.GetOrCreate();
      auto kept_child = std::make_unique<child_node_t[]>(1);
      kept_child[0] = std::move(child[i]);  // moves the node pointer too
      for (int sibling = 0; sibling < child_num; ++sibling) {
        if (sibling != i) {
          DeleteSubtreeLater(child[sibling].node.Take());
        }
      }
      child = std::move(kept_child);
      AddTreeMemoryBytes(-static_cast<ptrdiff_t>(
          static_cast<size_t>(child_num - 1) * kChildBytes));
      child_num = 1;
      return selected;
    }
  }

  for (int i = 0; i < child_num; ++i) {
    DeleteSubtreeLater(child[i].node.Take());
  }
  CreateSingleChildNode(move);
  return child[0].node.GetOrCreate();
}

NodeTree::NodeTree() { DeallocateTree(); }

NodeTree::~NodeTree() { DeleteSubtreeLater(std::move(gamebegin_node_)); }

bool NodeTree::ResetToPosition(uint64_t starting_pos_key,
                               const std::vector<lczero::Move>& moves) {
  const bool same_game =
      has_position_ && history_starting_pos_key_ == starting_pos_key;
  const bool can_reuse =
      same_game && current_position_moves_.size() <= moves.size() &&
      std::equal(current_position_moves_.begin(),
                 current_position_moves_.end(), moves.begin());
  if (!same_game) {
    DeallocateTree();
  }

  uct_node_t* prev_head = nullptr;
  current_head_ = gamebegin_node_.get();
  for (lczero::Move move : moves) {
    prev_head = current_head_;
    current_head_ = current_head_->ReleaseChildrenExceptOne(move);
  }

  // Moving backward to a pruned ancestor would leave only the previously
  // played child available from the new root, so restart that head.
  if (same_game && !can_reuse) {
    if (prev_head) {
      DeleteSubtreeLater(prev_head->child[0].node.Take());
      auto fresh = std::make_unique<uct_node_t>();
      current_head_ = fresh.get();
      prev_head->child[0].node.Reset(std::move(fresh));
    } else {
      DeallocateTree();
    }
  }

  history_starting_pos_key_ = starting_pos_key;
  current_position_moves_ = moves;
  has_position_ = true;
  return can_reuse;
}

void NodeTree::DeallocateTree() {
  DeleteSubtreeLater(std::move(gamebegin_node_));
  gamebegin_node_ = std::make_unique<uct_node_t>();
  current_head_ = gamebegin_node_.get();
  history_starting_pos_key_ = 0;
  current_position_moves_.clear();
  has_position_ = false;
}

}  // namespace dlshogi_mcts
