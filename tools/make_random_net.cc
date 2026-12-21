// Writes deterministic random JHBR5 networks (for tests and benchmarks).
//
//   make_random_net value  <out> [--l1 N] [--seed S]
//   make_random_net policy <out> [--l1 N] [--seed S] [--no-see]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "nnue/random_net.h"
#include "nnue/types.h"
#include "shogi/bitboard.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s value|policy <out> [--l1 N] [--seed S] [--no-see]\n", argv[0]);
    return 2;
  }
  const std::string kind = argv[1];
  const std::string out = argv[2];
  int l1 = kind == "value" ? 1024 : 4096;
  int l2 = jhbr5::nnue::kValueL2;
  int l3 = jhbr5::nnue::kValueL3;
  int res_blocks = 2;
  int h1 = 512;
  int h2 = 256;
  bool int8_trunk = false;
  bool deep_policy = false;
  bool move_feats = true;
  bool l2_skip = false;
  bool mlh = false;
  uint64_t seed = 1;
  bool see = true;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--l1") && i + 1 < argc) l1 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--l2") && i + 1 < argc) l2 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--l3") && i + 1 < argc) l3 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--int8-trunk")) int8_trunk = true;
    else if (!std::strcmp(argv[i], "--res-blocks") && i + 1 < argc) {
      res_blocks = std::atoi(argv[++i]);
      int8_trunk = true;
    } else if (!std::strcmp(argv[i], "--h1") && i + 1 < argc) {
      h1 = std::atoi(argv[++i]);
      deep_policy = true;
    } else if (!std::strcmp(argv[i], "--h2") && i + 1 < argc) {
      h2 = std::atoi(argv[++i]);
      deep_policy = true;
    } else if (!std::strcmp(argv[i], "--deep-policy")) deep_policy = true;
    else if (!std::strcmp(argv[i], "--no-move-feats")) move_feats = false;
    else if (!std::strcmp(argv[i], "--l2-skip")) l2_skip = true;
    else if (!std::strcmp(argv[i], "--mlh")) mlh = true;
    else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--no-see")) see = false;
  }
  lczero::ShogiTables::Init();
  jhbr5::nnue::Init();
  std::string err;
  bool ok = false;
  if (kind == "value") {
    ok = int8_trunk
             ? jhbr5::nnue::WriteRandomValueNetFS6(out, l1, l2, res_blocks, seed,
                                                   &err, l2_skip, mlh)
             : jhbr5::nnue::WriteRandomValueNet(out, l1, seed, &err, l2, l3, l2_skip);
  } else {
    ok = deep_policy
             ? jhbr5::nnue::WriteRandomPolicyNetMB4(out, l1, h1, h2, see,
                                                    move_feats, seed, &err)
             : jhbr5::nnue::WriteRandomPolicyNet(out, l1, see, seed, &err);
  }
  if (!ok) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  if (kind == "value" && int8_trunk) {
    std::printf("wrote %s (value FS6, l1=%d, l2=%d, res=%d, skip=%d, mlh=%d, seed=%llu)\n",
                out.c_str(), l1, l2, res_blocks, l2_skip ? 1 : 0, mlh ? 1 : 0,
                static_cast<unsigned long long>(seed));
  } else if (kind != "value" && deep_policy) {
    std::printf("wrote %s (policy MB4, l1=%d, h1=%d, h2=%d, feats=%d, seed=%llu)\n",
                out.c_str(), l1, h1, h2, move_feats ? 1 : 0,
                static_cast<unsigned long long>(seed));
  } else {
    std::printf("wrote %s (%s, l1=%d, l2=%d, l3=%d, skip=%d, seed=%llu)\n",
                out.c_str(), kind.c_str(), l1, l2, l3, l2_skip ? 1 : 0,
                static_cast<unsigned long long>(seed));
  }
  return 0;
}
