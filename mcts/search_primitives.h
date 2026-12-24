#pragma once

#include <vector>

#include "mcts/uct_node.h"

namespace dlshogi_mcts {

// One selected edge in a root-to-leaf MCTS playout.
struct trajectory_t {
  uct_node_t* parent = nullptr;
  unsigned child_idx = 0;
};

// Parameters needed by Monty/dlshogi PUCT + Gini + FPU selection. Root and
// non-root constants are selected by the caller before invoking SelectPuctChild().
struct PuctParameters {
  float c_init = 1.25f;
  float c_base = 19652.0f;
  float fpu_reduction = 0.0f;
  float fpu_policy_scale = 0.0f;
  // Gini-impurity cpuct scaling: when gini_scale > 0, c is multiplied by
  // clamp(gini_base + gini_scale * gini_impurity, gini_min, gini_max).
  float gini_scale = 0.0f;
  float gini_base = 1.0f;
  float gini_min = 0.25f;
  float gini_max = 2.5f;
  // Outcome-variance cpuct scaling: when variance_scale > 0, narrows c toward
  // 2*sqrt(Q*(1-Q)) in lopsided positions (1.0 at Q=0.5, lower near Q=0/1).
  float variance_scale = 0.0f;
};

// Outcome from the perspective of the player who traversed an edge. The
// ChildNode flag names follow dlshogi's opponent-result convention, so an edge
// win is represented by ChildNode::SetLose() and vice versa.
enum class EdgeOutcome { kWin, kLoss, kDraw };

// Mark a proven terminal edge and return its value from the edge mover's
// perspective. draw_value must also be from that player's perspective.
float ResolveTerminalEdge(child_node_t* edge, EdgeOutcome outcome,
                          float draw_value = 0.5f);

// Return a previously proven edge value. The caller supplies the draw value
// from the edge mover's perspective.
bool TryGetProvenEdgeValue(const child_node_t* edge, float draw_value,
                           float* value);

// Select a child using dlshogi's PUCT/FPU rule. This also propagates proven
// win/loss/draw states to parent and accumulates the selected prior for FPU.
unsigned SelectPuctChild(child_node_t* parent, uct_node_t* current,
                         const PuctParameters& params);

// Select the best child from an expanded node for final move and PV reporting.
// Proven winning moves (child.IsLose()) win immediately; proven losing moves
// (child.IsWin()) are skipped unless every legal move is proven losing.
// When lcb_stdevs > 0 and the highest-visit non-losing child has at least 16
// visits, non-losing children with visits >= max(16, ceil(max_visits *
// lcb_min_visit_ratio)) are ranked by Lower Confidence Bound:
//   lcb = q - lcb_stdevs * sqrt(max(q * (1 - q), 0.01f) / visits)
// Otherwise children are ranked by visit count (tie-broken by prior nnrate).
unsigned SelectBestChild(const uct_node_t* node, float lcb_stdevs = 0.0f,
                         float lcb_min_visit_ratio = 0.10f);

// Back up a value that is already expressed from the perspective of the
// player who traversed the final edge. Perspective is alternated exactly once
// per edge while walking toward the root.
// Returns false without updating the tree if the value or an existing
// accumulator is non-finite.
bool BackupTrajectory(const std::vector<trajectory_t>& trajectory,
                      float leaf_parent_value);

}  // namespace dlshogi_mcts
