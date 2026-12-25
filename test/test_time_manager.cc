#include <cmath>
#include <iostream>
#include <string>

#include "usi/time_manager.h"

namespace {

int failures = 0;

template <typename T, typename U>
void CheckEqual(const std::string& name, T actual, U expected) {
  if (actual == static_cast<T>(expected)) {
    std::cout << "  OK    " << name << '\n';
  } else {
    std::cout << "  FAIL  " << name << ": expected " << expected
              << ", got " << actual << '\n';
    ++failures;
  }
}

void CheckNear(const std::string& name, float actual, float expected) {
  if (std::fabs(actual - expected) < 0.0001f) {
    std::cout << "  OK    " << name << '\n';
  } else {
    std::cout << "  FAIL  " << name << ": expected " << expected
              << ", got " << actual << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using jhbr2::AdaptiveTimeController;
  using jhbr2::RootSearchSnapshot;
  using jhbr2::TimeControl;
  using jhbr2::TimeManager;
  using jhbr2::TimeManagementMode;
  using jhbr2::TimeOptions;
  using jhbr2::TimeStopReason;

  {
    const auto budget = TimeManager::Compute(TimeControl{}, TimeOptions{});
    CheckNear("node-only MCTS is unlimited", budget.mcts_time_seconds, 0.0f);
    CheckEqual("node-only has no move cap", budget.active_move_cap_ms, 0);
    CheckEqual("node-only has no hard deadline", budget.hard_deadline_ms, 0);
  }

  {
    TimeControl control;
    control.byoyomi_ms = 10000;
    const auto budget = TimeManager::Compute(control, TimeOptions{});
    CheckNear("byoyomi uses 90 percent", budget.mcts_time_seconds, 9.0f);
    CheckEqual("byoyomi hard deadline includes watchdog margin",
               budget.hard_deadline_ms, 11000);
  }

  {
    TimeControl control;
    control.main_time_ms = 100000;
    control.has_main_time = true;
    const auto budget = TimeManager::Compute(control, TimeOptions{});
    CheckNear("main time uses five percent", budget.mcts_time_seconds, 5.0f);
    CheckEqual("main-time watchdog margin", budget.hard_deadline_ms, 7000);
  }

  {
    TimeControl control;
    control.main_time_ms = 100000;
    control.increment_ms = 1000;
    control.has_main_time = true;
    const auto budget = TimeManager::Compute(control, TimeOptions{});
    CheckNear("increment contributes 80 percent", budget.mcts_time_seconds,
              5.8f);
  }

  TimeOptions tournament_options;
  tournament_options.max_move_time_ms = 15000;
  tournament_options.max_move_time_1m_ms = 9000;

  {
    TimeControl control;
    control.main_time_ms = 300000;
    control.has_main_time = true;
    const auto budget = TimeManager::Compute(control, tournament_options);
    CheckEqual("normal clock selects MaxMoveTime", budget.active_move_cap_ms,
               15000);
    CheckNear("normal cap reserves 500 ms", budget.mcts_time_seconds, 14.5f);
    CheckEqual("normal hard deadline", budget.hard_deadline_ms, 15000);
  }

  {
    TimeControl control;
    control.main_time_ms = 59999;
    control.byoyomi_ms = 20000;
    control.has_main_time = true;
    const auto budget = TimeManager::Compute(control, tournament_options);
    CheckEqual("below 60 seconds selects MaxMoveTime1m",
               budget.active_move_cap_ms, 9000);
    CheckNear("low-time cap reserves 500 ms", budget.mcts_time_seconds, 8.5f);
    CheckEqual("low-time hard deadline uses MaxMoveTime1m",
               budget.hard_deadline_ms, 9000);
  }

  {
    TimeControl control;
    control.main_time_ms = 60000;
    control.byoyomi_ms = 20000;
    control.has_main_time = true;
    const auto budget = TimeManager::Compute(control, tournament_options);
    CheckEqual("60-second boundary uses MaxMoveTime",
               budget.active_move_cap_ms, 15000);
    CheckNear("60-second MCTS cap", budget.mcts_time_seconds, 14.5f);
    CheckEqual("60-second hard deadline", budget.hard_deadline_ms, 15000);
  }

  {
    TimeControl control;
    control.main_time_ms = 40000;
    control.has_main_time = true;
    const auto budget = TimeManager::Compute(control, tournament_options);
    CheckNear("base allocation can finish before cap",
              budget.mcts_time_seconds, 2.0f);
    CheckEqual("low-time cap still bounds watchdog",
               budget.hard_deadline_ms, 9000);
  }

  {
    TimeControl control;
    control.main_time_ms = 40000;
    control.has_main_time = true;
    TimeOptions options;
    options.max_move_time_1m_ms = 9000;
    const auto budget = TimeManager::Compute(control, options);
    CheckEqual("low-time cap works without general cap",
               budget.active_move_cap_ms, 9000);
    CheckEqual("low-time-only cap controls watchdog",
               budget.hard_deadline_ms, 9000);
  }

  {
    TimeControl control;
    control.byoyomi_ms = 20000;
    const auto budget = TimeManager::Compute(control, tournament_options);
    CheckEqual("zero main time keeps general cap", budget.active_move_cap_ms,
               15000);
    CheckNear("zero-main byoyomi is generally capped",
              budget.mcts_time_seconds, 14.5f);
  }

  {
    TimeOptions options;
    options.max_move_time_ms = 500;
    const auto budget = TimeManager::Compute(TimeControl{}, options);
    CheckNear("small cap keeps 500 ms MCTS minimum",
              budget.mcts_time_seconds, 0.5f);
    CheckEqual("small cap is the hard deadline", budget.hard_deadline_ms, 500);
  }

  {
    TimeControl control;
    control.main_time_ms = 0;
    control.increment_ms = 1000;
    control.has_main_time = true;
    const auto budget = TimeManager::Compute(control, TimeOptions{});
    CheckNear("clock presence is independent of own main time",
              budget.mcts_time_seconds, 0.8f);
  }

  std::cout << "\n=== Adaptive allocation ===\n";

  {
    TimeControl control;
    control.byoyomi_ms = 1000;
    TimeOptions options;
    options.mode = TimeManagementMode::kOn;
    const auto budget = TimeManager::Compute(control, options);
    CheckEqual("1-second byoyomi earliest", budget.earliest_stop_ms, 900);
    CheckEqual("1-second byoyomi target", budget.target_stop_ms, 900);
    CheckEqual("1-second byoyomi latest", budget.latest_search_ms, 900);
    CheckEqual("1-second response reserve", budget.response_deadline_ms, 900);
    CheckEqual("pure byoyomi has no early stop", budget.allow_early_stop,
               false);
    CheckEqual("pure byoyomi has no extension", budget.allow_extension,
               false);
    CheckNear("active byoyomi uses safe deadline",
              budget.mcts_time_seconds, 0.9f);
  }

  {
    TimeControl control;
    control.main_time_ms = 100000;
    control.has_main_time = true;
    TimeOptions options;
    options.mode = TimeManagementMode::kOn;
    const auto opening = TimeManager::Compute(control, options);
    CheckEqual("opening phase target", opening.target_stop_ms, 2500);
    CheckEqual("opening phase earliest", opening.earliest_stop_ms, 250);
    CheckEqual("opening phase latest", opening.latest_search_ms, 4375);
    CheckEqual("opening extension enabled", opening.allow_extension, true);

    control.game_ply = 40;
    const auto middlegame = TimeManager::Compute(control, options);
    CheckEqual("middlegame phase target", middlegame.target_stop_ms, 7143);
    CheckEqual("middlegame phase latest", middlegame.latest_search_ms, 12500);
  }

  {
    TimeControl control;
    control.main_time_ms = 50000;
    control.has_main_time = true;
    control.game_ply = 40;
    TimeOptions options;
    options.mode = TimeManagementMode::kOn;
    const auto budget = TimeManager::Compute(control, options);
    CheckEqual("under-one-minute extension is capped",
               budget.latest_search_ms, 4463);

    control.main_time_ms = 9000;
    const auto emergency = TimeManager::Compute(control, options);
    CheckEqual("under-ten-second extension disabled",
               emergency.latest_search_ms, emergency.target_stop_ms);
    CheckEqual("under-ten-second flag", emergency.allow_extension, false);
  }

  {
    TimeControl control;
    control.move_time_ms = 5000;
    TimeOptions options;
    const auto shadow = TimeManager::Compute(control, options);
    CheckNear("shadow movetime controls MCTS", shadow.mcts_time_seconds,
              4.9f);
    CheckEqual("shadow movetime hard deadline", shadow.hard_deadline_ms,
               5000);
    options.mode = TimeManagementMode::kOn;
    const auto budget = TimeManager::Compute(control, options);
    CheckEqual("movetime reserves overhead", budget.target_stop_ms, 4900);
    CheckEqual("movetime has one deadline", budget.latest_search_ms, 4900);
    CheckEqual("movetime response deadline", budget.response_deadline_ms,
               4900);
  }

  {
    TimeControl control;
    control.has_main_time = true;
    control.increment_ms = 1000;
    TimeOptions options;
    options.mode = TimeManagementMode::kOn;
    const auto budget = TimeManager::Compute(control, options);
    CheckEqual("zero main clock cannot spend future increment",
               budget.response_deadline_ms, 1);
    CheckEqual("zero main clock responds immediately",
               budget.target_stop_ms, 1);
  }

  {
    TimeOptions options;
    options.mode = TimeManagementMode::kOn;
    options.max_move_time_ms = 500;
    const auto budget = TimeManager::Compute(TimeControl{}, options);
    CheckEqual("cap-only search uses its safe budget",
               budget.target_stop_ms, 400);
    CheckEqual("cap-only search does not extend",
               budget.latest_search_ms, 400);
    CheckEqual("cap-only search does not stop early",
               budget.allow_early_stop, false);
  }

  std::cout << "\n=== Adaptive decisions ===\n";

  jhbr2::TimeBudget policy;
  policy.mode = TimeManagementMode::kOn;
  policy.earliest_stop_ms = 100;
  policy.target_stop_ms = 1000;
  policy.latest_search_ms = 1750;
  policy.response_deadline_ms = 1900;
  policy.allow_early_stop = true;
  policy.allow_extension = true;

  {
    AdaptiveTimeController controller;
    controller.Reset(policy, 0);
    RootSearchSnapshot sample;
    sample.best_index = 0;
    sample.second_index = 1;
    controller.Update(sample);
    sample.elapsed_ms = 400;
    sample.new_playouts = 400;
    sample.best_visits = 5000;
    sample.second_visits = 100;
    sample.best_q = 0.55f;
    sample.second_q = 0.54f;
    const auto decision = controller.Update(sample);
    CheckEqual("dominant root stops early", decision.should_stop, true);
    CheckEqual("dominant root reason", static_cast<int>(decision.reason),
               static_cast<int>(TimeStopReason::kEarlyDominant));
  }

  {
    // Reused subtree inflates best_visits, but Q is tied (0.4454 vs 0.4452):
    // must NOT stop early.
    AdaptiveTimeController controller;
    controller.Reset(policy, 0);
    RootSearchSnapshot sample;
    sample.best_index = 0;
    sample.second_index = 1;
    controller.Update(sample);
    sample.elapsed_ms = 400;
    sample.new_playouts = 400;
    sample.best_visits = 50000;
    sample.second_visits = 100;
    sample.best_q = 0.4454f;
    sample.second_q = 0.4452f;
    const auto decision = controller.Update(sample);
    CheckEqual("tied Q with reused visits does not stop early",
               decision.should_stop, false);
  }

  {
    // Small Q inversion (second_q > best_q) must NEVER trigger early stop.
    AdaptiveTimeController controller;
    controller.Reset(policy, 0);
    RootSearchSnapshot sample;
    sample.best_index = 0;
    sample.second_index = 1;
    controller.Update(sample);
    sample.elapsed_ms = 400;
    sample.new_playouts = 400;
    sample.best_visits = 50000;
    sample.second_visits = 100;
    sample.best_q = 0.5187f;
    sample.second_q = 0.5264f;
    const auto decision = controller.Update(sample);
    CheckEqual("small Q inversion does not stop early",
               decision.should_stop, false);
  }

  {
    // Close visit battle right before target_stop_ms must NOT fire early stop
    // and bypass extension at target_stop_ms.
    AdaptiveTimeController controller;
    controller.Reset(policy, 0);
    RootSearchSnapshot sample;
    sample.best_index = 0;
    sample.second_index = 1;
    controller.Update(sample);
    sample.elapsed_ms = 950;
    sample.new_playouts = 950;
    sample.best_visits = 5500;
    sample.second_visits = 4700;
    sample.best_q = 0.55f;
    sample.second_q = 0.54f;
    auto decision = controller.Update(sample);
    CheckEqual("close battle before target does not stop early",
               decision.should_stop, false);
    sample.elapsed_ms = 1000;
    sample.new_playouts = 1000;
    decision = controller.Update(sample);
    CheckEqual("close battle at target triggers extension",
               decision.should_stop, false);
    CheckEqual("close battle activates extension flag",
               decision.extension_active, true);
  }

  {
    // Single legal move (second_index == -1) still stops early cleanly.
    AdaptiveTimeController controller;
    controller.Reset(policy, 0);
    RootSearchSnapshot sample;
    sample.best_index = 0;
    sample.second_index = -1;
    controller.Update(sample);
    sample.elapsed_ms = 400;
    sample.new_playouts = 400;
    sample.best_visits = 5000;
    sample.best_q = 0.50f;
    const auto decision = controller.Update(sample);
    CheckEqual("single legal move stops early", decision.should_stop, true);
    CheckEqual("single legal move reason", static_cast<int>(decision.reason),
               static_cast<int>(TimeStopReason::kEarlyDominant));
  }

  {
    AdaptiveTimeController controller;
    controller.Reset(policy, 256);
    RootSearchSnapshot sample;
    sample.elapsed_ms = 10;
    sample.best_index = 0;
    sample.best_proven = true;
    const auto decision = controller.Update(sample);
    CheckEqual("proven root stops immediately", decision.should_stop, true);
    CheckEqual("proven root reason", static_cast<int>(decision.reason),
               static_cast<int>(TimeStopReason::kProven));
  }

  {
    AdaptiveTimeController controller;
    controller.Reset(policy, 0);
    RootSearchSnapshot sample;
    sample.best_index = 0;
    sample.second_index = 1;
    controller.Update(sample);
    sample.elapsed_ms = 1000;
    sample.new_playouts = 1000;
    sample.best_visits = 1000;
    sample.second_visits = 900;
    sample.best_q = 0.40f;
    sample.second_q = 0.60f;
    auto decision = controller.Update(sample);
    CheckEqual("Q inversion starts extension", decision.should_stop, false);
    CheckEqual("Q inversion uses full extension",
               decision.effective_deadline_ms, 1750);
    sample.elapsed_ms = 1750;
    sample.new_playouts = 1750;
    decision = controller.Update(sample);
    CheckEqual("extension stops at latest", decision.should_stop, true);
    CheckEqual("extension latest reason", static_cast<int>(decision.reason),
               static_cast<int>(TimeStopReason::kLatest));
  }

  std::cout << "\n=== Fischer (300-2F) vs Floodgate (600-10F) vs Byoyomi ===\n";

  {
    // ShogiZone hayazashi-300-2F: 300s main + 2s inc, no byoyomi.
    // Equal-time 15s+0.1s SPRTs confirmed PhaseDivisor(ply)=14..40 beats
    // slower middlegame divisors (+32.7 to +54.7 Elo) due to MCTS tree reuse.
    TimeOptions opts;
    opts.mode = TimeManagementMode::kOn;
    opts.move_overhead_ms = 550;
    opts.max_extension_percent = 150;

    TimeControl c;
    c.has_main_time = true;
    c.main_time_ms = 300000;
    c.increment_ms = 2000;
    c.game_ply = 0;
    const auto b0 = TimeManager::Compute(c, opts);
    // 300000 / 40 + 0.8 * 2000 = 7500 + 1600 = 9100 ms
    CheckEqual("300-2F ply 0 target", b0.target_stop_ms, 9100);
    CheckEqual("300-2F respects configured 150% extension", b0.latest_search_ms,
               static_cast<int>(static_cast<int64_t>(b0.target_stop_ms) * 150 / 100));

    c.main_time_ms = 200000;
    c.game_ply = 50;
    const auto b50 = TimeManager::Compute(c, opts);
    // 200000 / 14 + 1600 = 15886 ms
    CheckEqual("300-2F ply 50 target", b50.target_stop_ms, 15886);
  }

  {
    // Floodgate 600-10F (increment >= 8000): must keep original PhaseDivisor(40)=14.
    TimeOptions opts;
    opts.mode = TimeManagementMode::kOn;
    opts.move_overhead_ms = 100;
    opts.max_extension_percent = 175;

    TimeControl fg;
    fg.has_main_time = true;
    fg.main_time_ms = 600000;
    fg.increment_ms = 10000;
    fg.game_ply = 40;
    const auto b = TimeManager::Compute(fg, opts);
    // 600000 / 14 + 0.8 * 10000 = 42857 + 8000 = 50857 ms
    CheckEqual("Floodgate 600-10F keeps PhaseDivisor=14", b.target_stop_ms,
               50857);
    CheckEqual("Floodgate 600-10F keeps 175% extension", b.latest_search_ms,
               static_cast<int>(static_cast<int64_t>(b.target_stop_ms) * 175 / 100));
  }

  {
    // Pure byoyomi (10s): must remain untouched.
    TimeOptions opts;
    opts.mode = TimeManagementMode::kOn;
    opts.move_overhead_ms = 100;

    TimeControl byo;
    byo.byoyomi_ms = 10000;
    const auto b = TimeManager::Compute(byo, opts);
    CheckEqual("pure 10s byoyomi target unchanged", b.target_stop_ms, 9900);
    CheckEqual("pure 10s byoyomi has no extension", b.allow_extension, false);
  }

  std::cout << "\n=== Summary: " << failures << " failed ===\n";
  return failures == 0 ? 0 : 1;
}
