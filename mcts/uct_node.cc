#include "mcts/uct_node.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

namespace dlshogi_mcts {
namespace {

// Releasing a large discarded branch can otherwise consume the next move's
// time budget. Ownership is transferred here before the new search starts.
class NodeGarbageCollector {
 public:
  NodeGarbageCollector() : worker_([this] { Run(); }) {}

  ~NodeGarbageCollector() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    worker_.join();
  }

  void DeleteLater(std::unique_ptr<uct_node_t> node) {
    if (!node) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_.push_back(std::move(node));
    }
    ready_.notify_one();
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
      }
      node.reset();
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::unique_ptr<uct_node_t>> pending_;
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

inline void AddTreeMemoryBytes(ptrdiff_t delta) {
  thread_local ThreadTreeMemoryDelta tl_delta;
  tl_delta.Add(delta);
}
}  // namespace

std::atomic<size_t>& TreeMemory::Bytes() {
  alignas(64) static std::atomic<size_t> bytes{0};
  return bytes;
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
