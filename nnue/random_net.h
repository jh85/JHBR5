// Deterministic random networks for tests and benchmarks (not for play).

#pragma once

#include <cstdint>
#include <string>

#include "nnue/types.h"

namespace jhbr5::nnue {

bool WriteRandomValueNet(const std::string& path, int l1, uint64_t seed,
                         std::string* err, int l2 = kValueL2, int l3 = kValueL3,
                         bool l2_skip = false);
bool WriteRandomPolicyNet(const std::string& path, int l1, bool see_doubling,
                          uint64_t seed, std::string* err);

}  // namespace jhbr5::nnue
