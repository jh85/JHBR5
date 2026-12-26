// Deterministic random networks for tests and benchmarks (not for play).

#pragma once

#include <cstdint>
#include <string>

#include "nnue/types.h"

namespace jhbr5::nnue {

bool WriteRandomValueNet(const std::string& path, int l1, uint64_t seed,
                         std::string* err, int l2 = kValueL2, int l3 = kValueL3,
                         bool l2_skip = false);
bool WriteRandomValueNetFS6(const std::string& path, int l1, int l2,
                            int num_res, uint64_t seed, std::string* err,
                            bool l2_skip = true, bool mlh = false);
bool WriteRandomValueNetFS7(const std::string& path, int l1, int sparse_dim,
                            int sp_channels, int sp_blocks, int fuse_h,
                            uint64_t seed, std::string* err,
                            bool l2_skip = true, bool mlh = true);
bool WriteRandomPolicyNet(const std::string& path, int l1, bool see_doubling,
                          uint64_t seed, std::string* err);
bool WriteRandomPolicyNetMB4(const std::string& path, int l1, int h1, int h2,
                             bool see_doubling, bool use_move_feats,
                             uint64_t seed, std::string* err);

}  // namespace jhbr5::nnue
