// Deterministic random networks for tests and benchmarks (not for play).

#pragma once

#include <cstdint>
#include <string>

namespace jhbr5::nnue {

bool WriteRandomValueNet(const std::string& path, int l1, uint64_t seed,
                         std::string* err);
bool WriteRandomPolicyNet(const std::string& path, int l1, bool see_doubling,
                          uint64_t seed, std::string* err);

// v2 architecture (docs/NNUE_V2_DESIGN.md): version=2 headers, king-bucketed
// group A, full-width SCReLU head (n_phase=8 for value, 0 for policy).
bool WriteRandomValueNetV2(const std::string& path, int l1, uint64_t seed,
                           std::string* err);
bool WriteRandomPolicyNetV2(const std::string& path, int l1, bool see_doubling,
                            uint64_t seed, std::string* err);

// v3 architecture (docs/NNUE_V3_DESIGN.md): version=3 header, v1 inputs,
// kStacks layer stacks with head widths l2/l3 (16, 32 or 64).
bool WriteRandomValueNetV3(const std::string& path, int l1, int l2, int l3,
                           int stack_fn, uint64_t seed, std::string* err);

// v4 architecture (docs/NNUE_V4_DESIGN.md): version=4 header, v1 head/group A,
// reduced group B (kGroupB4Inputs).
bool WriteRandomValueNetV4(const std::string& path, int l1, uint64_t seed,
                           std::string* err);

}  // namespace jhbr5::nnue
