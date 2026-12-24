#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#include "mcts/search_primitives.h"

namespace {

using dlshogi_mcts::BackupTrajectory;
using dlshogi_mcts::EdgeOutcome;
using dlshogi_mcts::PuctParameters;
using dlshogi_mcts::ResolveTerminalEdge;
using dlshogi_mcts::SelectBestChild;
using dlshogi_mcts::SelectPuctChild;
using dlshogi_mcts::TryGetProvenEdgeValue;
using dlshogi_mcts::child_node_t;
using dlshogi_mcts::trajectory_t;
using dlshogi_mcts::uct_node_t;

int failures = 0;

void Check(const char* name, bool condition) {
  if (condition) return;
  std::printf("  FAIL  %s\n", name);
  ++failures;
}

bool Near(float actual, float expected) {
  return std::fabs(actual - expected) < 1.0e-5f;
}

void InitNode(uct_node_t* node, int child_num) {
  node->child_num = static_cast<short>(child_num);
  node->child = std::make_unique<child_node_t[]>(child_num);
  node->InitChildNodes();
  node->SetEvaled();
}

void TestTerminalEdgeConvention() {
  child_node_t winning_edge;
  const float win =
      ResolveTerminalEdge(&winning_edge, EdgeOutcome::kWin);
  Check("edge win has value one", Near(win, 1.0f));
  Check("edge win marks opponent loss", winning_edge.IsLose());

  child_node_t losing_edge;
  const float loss =
      ResolveTerminalEdge(&losing_edge, EdgeOutcome::kLoss);
  Check("edge loss has value zero", Near(loss, 0.0f));
  Check("edge loss marks opponent win", losing_edge.IsWin());

  child_node_t drawing_edge;
  const float draw =
      ResolveTerminalEdge(&drawing_edge, EdgeOutcome::kDraw, 0.625f);
  Check("edge draw keeps mover draw value", Near(draw, 0.625f));
  Check("edge draw is proven", drawing_edge.IsDraw());

  float proven = -1.0f;
  Check("proven winning edge is readable",
        TryGetProvenEdgeValue(&winning_edge, 0.5f, &proven) &&
            Near(proven, 1.0f));
  Check("proven losing edge is readable",
        TryGetProvenEdgeValue(&losing_edge, 0.5f, &proven) &&
            Near(proven, 0.0f));
  Check("proven draw uses supplied mover value",
        TryGetProvenEdgeValue(&drawing_edge, 0.375f, &proven) &&
            Near(proven, 0.375f));
}

void TestTerminalBackupAlternatesOncePerEdge() {
  uct_node_t root;
  uct_node_t middle;
  uct_node_t leaf_parent;
  InitNode(&root, 1);
  InitNode(&middle, 1);
  InitNode(&leaf_parent, 1);

  // Production adds one virtual visit to every traversed edge before backup.
  for (uct_node_t* node : {&root, &middle, &leaf_parent}) {
    node->move_count.store(1, std::memory_order_relaxed);
    node->child[0].move_count.store(1, std::memory_order_relaxed);
  }

  const std::vector<trajectory_t> path = {
      {&root, 0}, {&middle, 0}, {&leaf_parent, 0}};
  BackupTrajectory(path, 1.0f);

  Check("last edge receives terminal parent win",
        Near(leaf_parent.child[0].win.load(), 1.0f));
  Check("middle edge receives one perspective flip",
        Near(middle.child[0].win.load(), 0.0f));
  Check("root edge receives two perspective flips",
        Near(root.child[0].win.load(), 1.0f));
  Check("backup resolves virtual visits exactly once",
        root.child[0].move_count.load() == 1 &&
            middle.child[0].move_count.load() == 1 &&
            leaf_parent.child[0].move_count.load() == 1);
}



void TestInvalidBackupIsContained() {
  uct_node_t root;
  InitNode(&root, 1);
  root.move_count.store(1, std::memory_order_relaxed);
  root.child[0].move_count.store(1, std::memory_order_relaxed);
  const std::vector<trajectory_t> path = {{&root, 0}};

  Check("NaN backup is rejected",
        !BackupTrajectory(path, std::numeric_limits<float>::quiet_NaN()));
  Check("rejected backup leaves parent accumulator unchanged",
        Near(root.win.load(), 0.0f));
  Check("rejected backup leaves child accumulator unchanged",
        Near(root.child[0].win.load(), 0.0f));
}

void TestParentQFpuForUnvisitedChildren() {
  uct_node_t node;
  InitNode(&node, 2);
  node.move_count.store(10, std::memory_order_relaxed);
  node.win.store(8.0f, std::memory_order_relaxed);
  node.visited_nnrate.store(0.25f, std::memory_order_relaxed);

  node.child[0].move_count.store(1, std::memory_order_relaxed);
  node.child[0].win.store(0.4f, std::memory_order_relaxed);
  node.child[0].nnrate = 0.0f;
  node.child[1].nnrate = 0.0f;

  PuctParameters params;
  params.c_init = 0.0f;
  params.c_base = 3.0e30f;  // Makes the exploration term zero here.
  params.fpu_reduction = 0.2f;

  // dlshogi FPU gives the unvisited child parent_q = 0.8 -
  // 0.2*sqrt(0.25) = 0.7, above the visited child's 0.4.
  Check("unvisited child uses reduced parent Q",
        SelectPuctChild(nullptr, &node, params) == 1);
}

void TestSelectedPriorAccumulatesForFpu() {
  uct_node_t node;
  InitNode(&node, 3);
  node.child[0].nnrate = 0.1f;
  node.child[1].nnrate = 0.7f;
  node.child[2].nnrate = 0.2f;

  PuctParameters params;
  const unsigned selected = SelectPuctChild(nullptr, &node, params);
  Check("initial PUCT selects highest prior", selected == 1);
  Check("selected prior is accumulated for FPU",
        Near(node.visited_nnrate.load(), 0.7f));

  // Subsequent visit to an already-visited child must NOT add its prior again.
  node.move_count.store(1, std::memory_order_relaxed);
  node.win.store(0.9f, std::memory_order_relaxed);
  node.child[1].move_count.store(1, std::memory_order_relaxed);
  node.child[1].win.store(0.9f, std::memory_order_relaxed);
  const unsigned second = SelectPuctChild(nullptr, &node, params);
  Check("re-visiting best child keeps visited_nnrate bounded",
        second == 1 && Near(node.visited_nnrate.load(), 0.7f));
}

void TestGiniScalingModulatesExploration() {
  // Two identical nodes except gini_impurity: low gini (sharp forced move)
  // exploits child 0 (higher Q), high gini (complex wide position) explores child 1.
  auto make_node = [](float gini) {
    auto n = std::make_unique<uct_node_t>();
    InitNode(n.get(), 2);
    n->move_count.store(4, std::memory_order_relaxed);
    n->win.store(2.4f, std::memory_order_relaxed);
    n->gini_impurity.store(gini, std::memory_order_relaxed);
    n->child[0].move_count.store(4, std::memory_order_relaxed);
    n->child[0].win.store(2.8f, std::memory_order_relaxed);  // Q = 0.70
    n->child[0].nnrate = 0.5f;
    n->child[1].move_count.store(0, std::memory_order_relaxed);
    n->child[1].nnrate = 0.20f;  // unvisited, Q = 0.60
    return n;
  };
  PuctParameters params;
  params.c_init = 0.6f;
  params.c_base = 19652.0f;
  params.fpu_reduction = 0.0f;
  params.gini_base = 0.5f;
  params.gini_scale = 1.0f;

  auto sharp = make_node(0.05f);  // mult = 0.55 -> s0=0.766 > s1=0.732
  auto wide = make_node(0.90f);   // mult = 1.40 -> s0=0.868 < s1=0.936
  Check("low Gini exploits proven move", SelectPuctChild(nullptr, sharp.get(), params) == 0);
  Check("high Gini explores unvisited candidate", SelectPuctChild(nullptr, wide.get(), params) == 1);
}

void TestPolicyAwareFpu() {
  uct_node_t node;
  InitNode(&node, 2);
  node.move_count.store(4, std::memory_order_relaxed);
  node.win.store(2.4f, std::memory_order_relaxed);  // Q = 0.60
  node.child[0].move_count.store(4, std::memory_order_relaxed);
  node.child[0].win.store(2.2f, std::memory_order_relaxed);  // Q = 0.55
  node.child[0].nnrate = 0.9f;
  node.child[1].move_count.store(0, std::memory_order_relaxed);
  node.child[1].nnrate = 0.05f;  // low prior unvisited

  PuctParameters params;
  params.c_init = 0.0f;
  params.c_base = 3.0e30f;
  params.fpu_reduction = 0.0f;
  params.fpu_policy_scale = 0.10f;  // penalizes unvisited child by 0.10*(1-0.05)=0.095 -> Q=0.505 < 0.55
  Check("policy-aware FPU lowers unvisited low-prior child below visited child",
        SelectPuctChild(nullptr, &node, params) == 0);
}

void TestDlshogiExplorationConstant() {
  uct_node_t node;
  InitNode(&node, 2);
  node.move_count.store(1, std::memory_order_relaxed);
  node.child[0].move_count.store(1, std::memory_order_relaxed);
  node.child[0].win.store(0.9f, std::memory_order_relaxed);
  node.child[0].nnrate = 0.0f;
  node.child[1].nnrate = 0.85f;

  PuctParameters params;
  params.c_init = 0.0f;
  params.c_base = 1.0f;

  // dlshogi uses log((sum + c_base + 1) / c_base). With sum=1 this
  // gives log(3), so the unvisited child's score exceeds 0.9. Omitting the
  // +1 would use log(2) and incorrectly keep child 0.
  Check("PUCT exploration constant includes dlshogi's plus one",
        SelectPuctChild(nullptr, &node, params) == 1);
}

void TestProvenStatePropagation() {
  PuctParameters params;

  child_node_t parent_with_winning_reply;
  uct_node_t has_winning_reply;
  InitNode(&has_winning_reply, 2);
  has_winning_reply.child[1].SetLose();
  Check("proven winning reply is selected immediately",
        SelectPuctChild(&parent_with_winning_reply, &has_winning_reply,
                        params) == 1);
  Check("winning current node marks incoming edge as opponent win",
        parent_with_winning_reply.IsWin());

  child_node_t parent_all_losses;
  uct_node_t all_losses;
  InitNode(&all_losses, 2);
  all_losses.child[0].SetWin();
  all_losses.child[1].SetWin();
  SelectPuctChild(&parent_all_losses, &all_losses, params);
  Check("all losing replies mark incoming edge as opponent loss",
        parent_all_losses.IsLose());

  child_node_t parent_forced_draw;
  uct_node_t forced_draw;
  InitNode(&forced_draw, 2);
  forced_draw.child[0].SetWin();
  forced_draw.child[1].SetDraw();
  forced_draw.child[1].nnrate = 0.5f;
  Check("draw is selected over a proven loss",
        SelectPuctChild(&parent_forced_draw, &forced_draw, params) == 1);
  Check("win-or-draw replies propagate draw",
        parent_forced_draw.IsDraw());
}

void TestEnteringKingRules() {
  lczero::ShogiTables::Init();
  // Black king in camp (rank 1), 10 pieces in camp (8 pawns + 1 gold + 1 rook = 14 pts),
  // plus 1 rook + 2 bishops (15 pts) in hand => 29 points total (legal piece counts).
  // CSARule27 (BLACK >= 28): win.
  // CSARule24 (BLACK >= 31): NOT win (29 < 31).
  // NoEnteringKing: NOT win.
  lczero::ShogiBoard b29;
  b29.SetFromSfen("KPPPPPPPP/R7G/9/9/9/9/9/9/k8 b R2B 1");
  const auto info29 = b29.ComputeEnteringKingInfo(lczero::BLACK);
  Check("entering king info counts 10 camp pieces", info29.pieces_in_camp == 10);
  Check("entering king info counts 29 points", info29.points == 29);
  Check("CSARule27 allows BLACK declaration at 29 pts",
        b29.CanDeclareWin(lczero::ShogiBoard::EnteringKingRule::kCsa27));
  Check("CSARule24 rejects BLACK declaration at 29 pts (< 31)",
        !b29.CanDeclareWin(lczero::ShogiBoard::EnteringKingRule::kCsa24));
  Check("NoEnteringKing rejects declaration",
        !b29.CanDeclareWin(lczero::ShogiBoard::EnteringKingRule::kNone));

  // Add 2 more pawns in hand => 31 points: CSARule24 now allows declaration.
  lczero::ShogiBoard b31;
  b31.SetFromSfen("KPPPPPPPP/R7G/9/9/9/9/9/9/k8 b R2B2P 1");
  Check("CSARule24 allows BLACK declaration at 31 pts",
        b31.CanDeclareWin(lczero::ShogiBoard::EnteringKingRule::kCsa24));
}

void TestVarianceScalingNarrowsLopsidedExploration() {
  // Two visited children: child 0 has slightly higher Q (0.995 vs 0.990)
  // while child 1 has much higher prior (0.8 vs 0.2). At high variance_scale
  // near Q=0.99, c narrows enough that Q dominates prior.
  uct_node_t node;
  InitNode(&node, 2);
  node.move_count.store(100);
  node.win.store(99.2f);
  node.child[0].nnrate = 0.2f;
  node.child[0].move_count.store(50);
  node.child[0].win.store(50.0f * 0.995f);
  node.child[1].nnrate = 0.8f;
  node.child[1].move_count.store(50);
  node.child[1].win.store(50.0f * 0.990f);

  PuctParameters wide;
  wide.c_init = 1.25f;
  wide.variance_scale = 0.0f;
  Check("without variance scaling, high-prior passive move wins at Q=0.99",
        SelectPuctChild(nullptr, &node, wide) == 1);

  PuctParameters focused = wide;
  focused.c_init = 0.08f;
  focused.variance_scale = 0.8f;
  Check("with variance scaling, higher-Q move wins at Q=0.99",
        SelectPuctChild(nullptr, &node, focused) == 0);
}

void TestSelectBestChildLcb() {
  // 1. Stale/draw-inflated visits scenario (ShogiZone Game #20 ply 97):
  // child 0 has 13.58M visits at Q=0.5054; child 1 has 5.45M visits at Q=0.5253.
  {
    uct_node_t node;
    InitNode(&node, 2);
    node.child[0].move_count.store(13580228);
    node.child[0].win.store(13580228.0f * 0.5054f);
    node.child[0].nnrate = 0.5f;
    node.child[1].move_count.store(5449277);
    node.child[1].win.store(5449277.0f * 0.5253f);
    node.child[1].nnrate = 0.5f;

    Check("raw visits (lcb_stdevs=0) keeps higher-visit stale child",
          SelectBestChild(&node, 0.0f, 0.10f) == 0);
    Check("LCB (lcb_stdevs=2.0) overturns stale-visit child for higher-Q move",
          SelectBestChild(&node, 2.0f, 0.10f) == 1);
    Check("LCB (lcb_stdevs=4.0) also overturns stale-visit child",
          SelectBestChild(&node, 4.0f, 0.10f) == 1);
  }

  // 2. Low-visit noise guard: noisy high-Q child below min_visit_ratio is ignored.
  {
    uct_node_t node;
    InitNode(&node, 3);
    node.child[0].move_count.store(1000);
    node.child[0].win.store(550.0f);  // Q = 0.55
    node.child[0].nnrate = 0.6f;
    node.child[1].move_count.store(10);
    node.child[1].win.store(9.0f);    // Q = 0.90, below 10% visit floor
    node.child[1].nnrate = 0.2f;
    node.child[2].move_count.store(120);
    node.child[2].win.store(68.4f);   // Q = 0.57, LCB=0.57-2*sqrt(0.245/120)=0.4796 < 0.5185
    node.child[2].nnrate = 0.2f;

    Check("LCB ignores noisy low-visit move and uncertain runner-up",
          SelectBestChild(&node, 2.0f, 0.10f) == 0);
  }

  // 3. Proven win always wins immediately; proven losses are skipped; all-loss
  // falls back to highest visits cleanly.
  {
    uct_node_t node;
    InitNode(&node, 3);
    node.child[0].move_count.store(10000);
    node.child[0].win.store(8000.0f);
    node.child[0].SetWin();  // proven loss for mover
    node.child[1].move_count.store(500);
    node.child[1].win.store(250.0f);
    node.child[2].move_count.store(1);
    node.child[2].win.store(1.0f);
    node.child[2].SetLose();  // proven win for mover

    Check("LCB selects proven win immediately regardless of visits",
          SelectBestChild(&node, 2.0f, 0.10f) == 2);

    uct_node_t no_win;
    InitNode(&no_win, 2);
    no_win.child[0].move_count.store(10000);
    no_win.child[0].win.store(9000.0f);
    no_win.child[0].SetWin();
    no_win.child[1].move_count.store(100);
    no_win.child[1].win.store(40.0f);
    Check("LCB skips proven loss even with huge visits",
          SelectBestChild(&no_win, 2.0f, 0.10f) == 1);

    uct_node_t all_loss;
    InitNode(&all_loss, 2);
    all_loss.child[0].move_count.store(50);
    all_loss.child[0].SetWin();
    all_loss.child[1].move_count.store(500);
    all_loss.child[1].SetWin();
    Check("all-losing node falls back to highest-visit child",
          SelectBestChild(&all_loss, 2.0f, 0.10f) == 1);
  }
}

}  // namespace

int main() {
  TestTerminalEdgeConvention();
  TestTerminalBackupAlternatesOncePerEdge();
  TestInvalidBackupIsContained();
  TestParentQFpuForUnvisitedChildren();
  TestSelectedPriorAccumulatesForFpu();
  TestGiniScalingModulatesExploration();
  TestPolicyAwareFpu();
  TestDlshogiExplorationConstant();
  TestProvenStatePropagation();
  TestEnteringKingRules();
  TestVarianceScalingNarrowsLopsidedExploration();
  TestSelectBestChildLcb();

  std::printf("\n=== Search primitives: %d failed ===\n", failures);
  return failures == 0 ? 0 : 1;
}
