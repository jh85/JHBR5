// Writes deterministic random JHBR5 networks (for tests and benchmarks).
//
//   make_random_net value  <out> [--l1 N] [--seed S] [--arch v1|v2|v3|v4] [--l2 N] [--l3 N] [--stack-fn 1|2]
//   make_random_net policy <out> [--l1 N] [--seed S] [--no-see] [--arch v1|v2]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "nnue/random_net.h"
#include "nnue/types.h"
#include "shogi/bitboard.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s value|policy <out> [--l1 N] [--seed S] [--no-see] [--arch v1|v2|v3|v4] [--l2 N] [--l3 N] [--stack-fn 1|2]\n", argv[0]);
    return 2;
  }
  const std::string kind = argv[1];
  const std::string out = argv[2];
  int l1 = kind == "value" ? 1024 : 4096;
  uint64_t seed = 1;
  bool see = true;
  bool v2 = false;
  bool v3 = false;
  bool v4 = false;
  int l2 = 16, l3 = 32, stack_fn = 1;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--l1") && i + 1 < argc) l1 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--no-see")) see = false;
    else if (!std::strcmp(argv[i], "--arch") && i + 1 < argc) {
      ++i;
      v2 = !std::strcmp(argv[i], "v2");
      v3 = !std::strcmp(argv[i], "v3");
      v4 = !std::strcmp(argv[i], "v4");
    }
    else if (!std::strcmp(argv[i], "--l2") && i + 1 < argc) l2 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--l3") && i + 1 < argc) l3 = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--stack-fn") && i + 1 < argc) stack_fn = std::atoi(argv[++i]);
  }
  lczero::ShogiTables::Init();
  jhbr5::nnue::Init();
  std::string err;
  bool ok;
  if (kind == "value") {
    ok = v4   ? jhbr5::nnue::WriteRandomValueNetV4(out, l1, seed, &err)
         : v3 ? jhbr5::nnue::WriteRandomValueNetV3(out, l1, l2, l3, stack_fn, seed, &err)
         : v2 ? jhbr5::nnue::WriteRandomValueNetV2(out, l1, seed, &err)
              : jhbr5::nnue::WriteRandomValueNet(out, l1, seed, &err);
  } else {
    ok = v2 ? jhbr5::nnue::WriteRandomPolicyNetV2(out, l1, see, seed, &err)
            : jhbr5::nnue::WriteRandomPolicyNet(out, l1, see, seed, &err);
  }
  if (!ok) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  std::printf("wrote %s (%s, arch=%s, l1=%d, seed=%llu)\n", out.c_str(), kind.c_str(),
              v4 ? "v4" : v3 ? "v3" : v2 ? "v2" : "v1", l1, static_cast<unsigned long long>(seed));
  return 0;
}
