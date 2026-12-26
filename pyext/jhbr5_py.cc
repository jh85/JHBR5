// JHBR5 Python bindings: the engine's feature/bucket mapping, record I/O and
// batch preparation for the trainer. The trainer must not re-implement any
// mapping; everything below calls the same C++ the engine runs.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nnue/features.h"
#include "nnue/move_buckets.h"
#include "nnue/net_format.h"
#include "nnue/record.h"
#include "nnue/types.h"
#include "shogi/bitboard.h"
#include "shogi/board.h"

namespace py = pybind11;
using namespace jhbr5;
using lczero::Move;
using lczero::MoveList;
using lczero::ShogiBoard;

namespace {

void EnsureInit() {
  static bool done = false;
  if (!done) {
    lczero::ShogiTables::Init();
    nnue::Init();
    done = true;
  }
}

ShogiBoard BoardFromSfen(const std::string& sfen) {
  ShogiBoard b;
  if (!b.SetFromSfen(sfen)) throw std::invalid_argument("bad sfen: " + sfen);
  return b;
}

template <int N>
py::array_t<int64_t> ToArray(const nnue::FeatureList<N>& f) {
  py::array_t<int64_t> a(f.n);
  auto r = a.mutable_unchecked<1>();
  for (int i = 0; i < f.n; ++i) r(i) = f.idx[i];
  return a;
}

template <typename T>
py::array_t<T> Vec(const std::vector<T>& v) {
  py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
  if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
  return a;
}

// Streams records from a list of shard files into training batches.
class BatchReader {
 public:
  BatchReader(std::vector<std::string> paths, int batch_size, int shuffle_buffer,
              uint64_t seed, bool require_dist, bool see, bool loop, bool move_fallback)
      : paths_(std::move(paths)),
        batch_size_(batch_size),
        shuffle_buffer_(std::max(shuffle_buffer, batch_size)),
        rng_(seed),
        require_dist_(require_dist),
        see_(see),
        loop_(loop),
        move_fallback_(move_fallback) {
    EnsureInit();
    if (paths_.empty()) throw std::invalid_argument("no shard paths");
  }

  py::object Next() {
    std::vector<data::Record> batch;
    {
      py::gil_scoped_release release;
      batch = Take();
    }
    if (batch.empty()) return py::none();
    return Prepare(batch);
  }

  uint64_t records_read() const { return records_read_; }

 private:
  // Up to kOpenReaders shards are read round-robin so that a batch mixes
  // records from many files (shards are time-ordered chunks of games).
  static constexpr size_t kOpenReaders = 16;

  // Opens the next shard into slot `slot`; false when no shard is left.
  bool OpenNextInto(size_t slot) {
    while (true) {
      if (file_index_ >= paths_.size()) {
        if (!loop_ || paths_.empty()) return false;
        file_index_ = 0;
        std::shuffle(paths_.begin(), paths_.end(), rng_);
        ++epoch_;
      }
      std::string err;
      if (readers_[slot].Open(paths_[file_index_++], &err)) return true;
    }
  }

  bool ReadOne(data::Record* r) {
    if (readers_.empty()) {
      std::shuffle(paths_.begin(), paths_.end(), rng_);
      readers_.resize(std::min(kOpenReaders, paths_.size()));
      live_.assign(readers_.size(), false);
      for (size_t i = 0; i < readers_.size(); ++i) live_[i] = OpenNextInto(i);
    }
    for (size_t tries = 0; tries < 2 * readers_.size() + 2; ++tries) {
      const size_t slot = next_slot_++ % readers_.size();
      if (!live_[slot]) continue;
      if (readers_[slot].Next(r)) {
        ++records_read_;
        // A record without a distribution can still train the policy on its
        // played move (game records); require_dist without fallback skips it.
        if (require_dist_ && r->head.n_dist == 0 && !(move_fallback_ && r->head.move != 0)) {
          --tries;
          continue;
        }
        return true;
      }
      live_[slot] = OpenNextInto(slot);
      if (std::none_of(live_.begin(), live_.end(), [](bool b) { return b; })) return false;
    }
    return false;
  }

  std::vector<data::Record> Take() {
    // Fill the shuffle buffer, then pop random records.
    data::Record r;
    while (buffer_.size() < static_cast<size_t>(shuffle_buffer_) && !exhausted_) {
      if (ReadOne(&r)) {
        buffer_.push_back(std::move(r));
      } else {
        exhausted_ = true;
      }
    }
    std::vector<data::Record> out;
    while (!buffer_.empty() && static_cast<int>(out.size()) < batch_size_) {
      const size_t i = rng_() % buffer_.size();
      out.push_back(std::move(buffer_[i]));
      buffer_[i] = std::move(buffer_.back());
      buffer_.pop_back();
    }
    return out;
  }

  py::dict Prepare(const std::vector<data::Record>& batch) {
    const size_t n = batch.size();
    std::vector<int64_t> a_us, a_them, b, b_slot, p;
    std::vector<int64_t> a_us_off{0}, a_them_off{0}, b_off{0}, b_slot_off{0}, p_off{0};
    std::vector<int64_t> a_us_kp, a_them_kp;
    std::vector<int64_t> v_bucket(n);
    std::vector<int64_t> mv_bucket, mv_base_bucket, mv_off{0};
    std::vector<int32_t> mv_tact_mask;
    std::vector<float> mv_visits, score(n), result(n);
    std::vector<int32_t> ply(n), plies_left(n), n_moves(n);
    std::vector<uint8_t> has_dist(n), flags(n);
    nnue::FeatureList<nnue::kMaxActiveA> fa;
    nnue::FeatureList<nnue::kMaxActiveB> fb;
    nnue::FeatureList<nnue::kMaxActivePolicy> fp;
    {
      py::gil_scoped_release release;
      ShogiBoard board;
      for (size_t i = 0; i < n; ++i) {
        const data::Record& r = batch[i];
        lczero::PackedSfen packed;
        std::memcpy(packed.data.data(), r.head.sfen, 32);
        if (!board.SetFromPackedSfen(packed, std::max<int>(1, r.head.game_ply))) {
          throw std::runtime_error("record has an undecodable packed sfen");
        }
        const lczero::Color stm = board.side_to_move();
        v_bucket[i] = nnue::ValueBucket(board);
        nnue::GroupAFeatures(board, stm, &fa);
        for (int f = 0; f < fa.n; ++f) {
          a_us.push_back(fa.idx[f]);
          a_us_kp.push_back(nnue::KPrelIndex(fa.idx[f]));
        }
        a_us_off.push_back(static_cast<int64_t>(a_us.size()));
        nnue::GroupAFeatures(board, ~stm, &fa);
        for (int f = 0; f < fa.n; ++f) {
          a_them.push_back(fa.idx[f]);
          a_them_kp.push_back(nnue::KPrelIndex(fa.idx[f]));
        }
        a_them_off.push_back(static_cast<int64_t>(a_them.size()));
        const int n_slots = nnue::GroupBFeatures(board, &fb);
        b.insert(b.end(), fb.idx, fb.idx + fb.n);
        b_off.push_back(static_cast<int64_t>(b.size()));
        b_slot.insert(b_slot.end(), fb.idx, fb.idx + n_slots);
        b_slot_off.push_back(static_cast<int64_t>(b_slot.size()));
        nnue::PolicyFeatures(board, &fp);
        p.insert(p.end(), fp.idx, fp.idx + fp.n);
        p_off.push_back(static_cast<int64_t>(p.size()));

        score[i] = static_cast<float>(r.head.score);
        result[i] = static_cast<float>(r.head.result);
        ply[i] = r.head.game_ply;
        plies_left[i] = r.head.reserved;
        has_dist[i] = r.head.n_dist > 0 || (move_fallback_ && r.head.move != 0);
        flags[i] = r.head.flags;

        // Policy target: every legal move gets a bucket; visits from the
        // distribution (0 if absent).
        MoveList moves = board.GenerateLegalMoves();
        const nnue::MoveBucketContext mb_ctx = nnue::MakeMoveBucketContext(board);
        const nnue::MoveTacticalContext tact_ctx =
            nnue::MakeMoveTacticalContext(board, mb_ctx);
        n_moves[i] = moves.size();
        for (int m = 0; m < moves.size(); ++m) {
          const int base_bk = nnue::MoveBucket(board, mb_ctx, moves[m]);
          const bool see_good = nnue::MoveSeeGood(board, moves[m]);
          const int bk = see_ ? (base_bk + (see_good ? nnue::kNumBuckets : 0)) : base_bk;
          const bool check = nnue::MoveGivesCheck(board, mb_ctx, moves[m]);
          const uint32_t mask = nnue::MoveTacticalMask(
              board, mb_ctx, tact_ctx, moves[m], check, see_good);
          mv_bucket.push_back(bk);
          mv_base_bucket.push_back(nnue::BaseBucketOf(bk));
          mv_tact_mask.push_back(static_cast<int32_t>(mask));
          float visits = 0.0f;
          if (r.dist.empty()) {
            if (move_fallback_ && r.head.move == moves[m].raw()) visits = 1.0f;
          } else {
            for (const auto& d : r.dist) {
              if (d.move == moves[m].raw()) {
                visits = static_cast<float>(d.visits);
                break;
              }
            }
          }
          mv_visits.push_back(visits);
        }
        mv_off.push_back(static_cast<int64_t>(mv_bucket.size()));
      }
    }
    py::dict d;
    d["n"] = static_cast<int>(n);
    d["a_us_idx"] = Vec(a_us);
    d["a_us_off"] = Vec(a_us_off);
    d["a_them_idx"] = Vec(a_them);
    d["a_them_off"] = Vec(a_them_off);
    d["a_us_kp"] = Vec(a_us_kp);
    d["a_them_kp"] = Vec(a_them_kp);
    d["b_idx"] = Vec(b);
    d["b_off"] = Vec(b_off);
    d["b_slot_idx"] = Vec(b_slot);
    d["b_slot_off"] = Vec(b_slot_off);
    d["v_bucket"] = Vec(v_bucket);
    d["p_idx"] = Vec(p);
    d["p_off"] = Vec(p_off);
    d["score"] = Vec(score);
    d["result"] = Vec(result);
    d["ply"] = Vec(ply);
    d["plies_left"] = Vec(plies_left);
    d["has_dist"] = Vec(has_dist);
    d["flags"] = Vec(flags);
    d["mv_bucket"] = Vec(mv_bucket);
    d["mv_base_bucket"] = Vec(mv_base_bucket);
    d["mv_tact_mask"] = Vec(mv_tact_mask);
    d["mv_off"] = Vec(mv_off);
    d["mv_visits"] = Vec(mv_visits);
    d["n_moves"] = Vec(n_moves);
    return d;
  }

  std::vector<std::string> paths_;
  int batch_size_;
  int shuffle_buffer_;
  std::mt19937_64 rng_;
  bool require_dist_;
  bool see_;
  bool loop_;
  bool move_fallback_;
  std::vector<data::RecordReader> readers_;
  std::vector<bool> live_;
  size_t next_slot_ = 0;
  size_t file_index_ = 0;
  int epoch_ = 0;
  bool exhausted_ = false;
  std::vector<data::Record> buffer_;
  uint64_t records_read_ = 0;
};

class PyRecordWriter {
 public:
  explicit PyRecordWriter(const std::string& path) {
    EnsureInit();
    std::string err;
    if (!writer_.Open(path, &err)) throw std::runtime_error(err);
  }
  void Write(const std::string& sfen, int score, const std::string& move_usi, int ply,
             int result, const std::vector<std::pair<std::string, int>>& dist, int flags,
             int plies_left) {
    ShogiBoard board = BoardFromSfen(sfen);
    data::Record r;
    lczero::PackedSfen packed;
    if (!board.ToPackedSfen(&packed)) throw std::runtime_error("cannot pack " + sfen);
    std::memcpy(r.head.sfen, packed.data.data(), 32);
    r.head.score = static_cast<int16_t>(std::clamp(score, -32000, 32000));
    r.head.move = move_usi.empty() ? 0 : Move::Parse(move_usi).raw();
    r.head.game_ply = static_cast<uint16_t>(std::max(ply, 0));
    r.head.result = static_cast<int8_t>(std::clamp(result, -1, 1));
    r.head.flags = static_cast<uint8_t>(flags);
    r.head.reserved = static_cast<uint16_t>(std::clamp(plies_left, 0, 65535));
    int max_v = 0;
    for (const auto& [usi, v] : dist) max_v = std::max(max_v, v);
    for (const auto& [usi, v] : dist) {
      if (v <= 0) continue;
      data::DistEntry e;
      e.move = Move::Parse(usi).raw();
      e.visits = static_cast<uint16_t>(std::max<long long>(1, 65535LL * v / max_v));
      r.dist.push_back(e);
    }
    if (!writer_.Write(r)) throw std::runtime_error("write failed");
  }
  void Close() { writer_.Close(); }
  uint64_t written() const { return writer_.written(); }

 private:
  data::RecordWriter writer_;
};

nnue::DType DTypeOf(const py::array& a) {
  const auto dt = a.dtype();
  if (dt.is(py::dtype::of<int8_t>())) return nnue::DType::kI8;
  if (dt.is(py::dtype::of<int16_t>())) return nnue::DType::kI16;
  if (dt.is(py::dtype::of<int32_t>())) return nnue::DType::kI32;
  if (dt.is(py::dtype::of<float>())) return nnue::DType::kF32;
  throw std::invalid_argument("tensor dtype must be int8, int16, int32 or float32");
}

void WriteNet(const std::string& path, int kind, const std::vector<uint32_t>& l1, int l2,
              int l3, int qa, int qb, int q_pst, bool see, const py::dict& tensors) {
  EnsureInit();
  nnue::NetWriter w;
  std::vector<py::array> keep;  // keep contiguous copies alive until written
  for (auto item : tensors) {
    const std::string name = py::str(item.first);
    py::array a = py::array::ensure(item.second, py::array::c_style | py::array::forcecast);
    keep.push_back(a);
  }
  size_t i = 0;
  for (auto item : tensors) {
    const std::string name = py::str(item.first);
    const py::array& a = keep[i++];
    std::vector<uint64_t> shape(a.shape(), a.shape() + a.ndim());
    w.AddTensor(name.c_str(), DTypeOf(a), shape, a.data());
  }
  nnue::NetHeader h{};
  h.kind = static_cast<uint32_t>(kind);
  h.feature_set_id = (kind == nnue::kNetKindPolicy) ? nnue::PolicyFeatureSetId()
                                                    : nnue::ValueFeatureSetId();
  h.bucket_table_id = kind == nnue::kNetKindPolicy ? nnue::BucketTableId(see) : 0;
  for (size_t k = 0; k < l1.size() && k < 4; ++k) h.l1[k] = l1[k];
  h.l2 = static_cast<uint32_t>(l2);
  h.l3 = static_cast<uint32_t>(l3);
  h.qa = static_cast<uint32_t>(qa);
  h.qb = static_cast<uint32_t>(qb);
  h.q_pst = static_cast<uint32_t>(q_pst);
  std::string err;
  if (!w.Write(path, h, &err)) throw std::runtime_error(err);
}

}  // namespace

PYBIND11_MODULE(jhbr5, m) {
  m.doc() = "JHBR5 engine bindings: feature mapping, move buckets, record I/O";
  EnsureInit();

  m.attr("KING_BUCKETS") = nnue::kKingBuckets;
  m.attr("VALUE_STACKS") = nnue::kValueStacks;
  m.attr("GROUP_A_INPUTS") = nnue::kGroupAInputs;
  m.attr("GROUP_B_INPUTS") = nnue::kGroupBInputs;
  m.attr("GROUP_B_INPUTS_FS4") = nnue::kGroupBInputsFS4;
  m.attr("GROUP_B_INPUTS_FS3") = nnue::kGroupBInputsFS3;
  m.attr("KING_ZONE_INPUTS") = nnue::kKingZoneInputs;
  m.attr("ENTERING_KING_INPUTS") = nnue::kEnteringKingInputs;
  m.attr("MATERIAL_OFF") = nnue::kMaterialOff;
  m.attr("MATERIAL_INPUTS") = nnue::kMaterialInputs;
  m.attr("POLICY_INPUTS") = nnue::kPolicyInputs;
  m.attr("NUM_SLOTS") = nnue::kNumSlots;
  m.attr("BASE_BUCKETS") = nnue::kBaseBuckets;
  m.attr("NUM_BUCKETS") = nnue::kNumBuckets;
  m.attr("NUM_BUCKETS_SEE") = nnue::kNumBucketsSee;
  m.attr("KPREL_INPUTS") = nnue::kKPrelInputs;
  m.attr("MAX_ACTIVE_A") = nnue::kMaxActiveA;
  m.attr("MAX_ACTIVE_B") = nnue::kMaxActiveB;
  m.attr("MAX_ACTIVE_POLICY") = nnue::kMaxActivePolicy;
  m.attr("QA") = nnue::kQA;
  m.attr("DENSE_QW") = nnue::kDenseQW;
  m.attr("DENSE_SHIFT") = nnue::kDenseShift;
  m.attr("POLICY_SHIFT") = nnue::kPolicyShift;
  m.attr("POLICY_FACTOR") = nnue::kPolicyFactor;
  m.attr("POLICY_QB") = nnue::kPolicyQB;
  m.attr("Q_PST") = nnue::kQPst;
  m.attr("VALUE_L2") = nnue::kValueL2;
  m.attr("MAX_VALUE_L2") = nnue::kMaxValueL2;
  m.attr("VALUE_L3") = nnue::kValueL3;
  m.attr("MAX_VALUE_L3") = nnue::kMaxValueL3;
  m.attr("MAX_VALUE_RES_BLOCKS") = nnue::kMaxValueResBlocks;
  m.attr("POLICY_MOVE_FEATS") = nnue::kPolicyMoveFeats;
  m.attr("MAX_POLICY_H1") = nnue::kMaxPolicyH1;
  m.attr("MAX_POLICY_H2") = nnue::kMaxPolicyH2;
  m.attr("SPATIAL_EMB_Q") = nnue::kSpatialEmbQ;
  m.attr("SPATIAL_EMB_SHIFT") = nnue::kSpatialEmbShift;
  m.attr("SPATIAL_CTX_INPUTS") = nnue::kSpatialCtxInputs;
  m.attr("NET_KIND_VALUE") = nnue::kNetKindValue;
  m.attr("NET_KIND_POLICY") = nnue::kNetKindPolicy;
  m.attr("MAX_LEGAL_MOVES") = lczero::kMaxLegalMoves;

  m.def("feature_set_id", [] { return nnue::FeatureSetId(); });
  m.def("kprel_index", [](py::array_t<int64_t> idx) {
    auto r = idx.unchecked<1>();
    py::array_t<int64_t> out(r.shape(0));
    auto o = out.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < r.shape(0); ++i) o(i) = nnue::KPrelIndex(static_cast<int>(r(i)));
    return out;
  }, "King-relative factoriser index for group-A feature indices (training only)");
  m.def("base_bucket_of", [](py::array_t<int64_t> idx) {
    auto r = idx.unchecked<1>();
    py::array_t<int64_t> out(r.shape(0));
    auto o = out.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < r.shape(0); ++i) o(i) = nnue::BaseBucketOf(static_cast<int>(r(i)));
    return out;
  }, "Base move bucket in [0, BASE_BUCKETS) for policy output rows (factorised training)");
  m.def("bucket_table_id", [](bool see) { return nnue::BucketTableId(see); }, py::arg("see") = true);

  m.def("value_bucket", [](const std::string& sfen) {
    return nnue::ValueBucket(BoardFromSfen(sfen));
  }, "Phase output stack bucket in [0, VALUE_STACKS) for an sfen");
  m.def("value_features", [](const std::string& sfen) {
    ShogiBoard b = BoardFromSfen(sfen);
    nnue::FeatureList<nnue::kMaxActiveA> a1, a2;
    nnue::FeatureList<nnue::kMaxActiveB> fb;
    nnue::GroupAFeatures(b, b.side_to_move(), &a1);
    nnue::GroupAFeatures(b, ~b.side_to_move(), &a2);
    const int n_slots = nnue::GroupBFeatures(b, &fb);
    py::array_t<int64_t> b_slots(n_slots);
    auto r = b_slots.mutable_unchecked<1>();
    for (int i = 0; i < n_slots; ++i) r(i) = fb.idx[i];
    return py::make_tuple(ToArray(a1), ToArray(a2), ToArray(fb), b_slots, nnue::ValueBucket(b));
  }, "Group A (stm), Group A (opp), Group B, Group B slots (<NUM_SLOTS), and phase stack bucket");
  m.def("policy_features", [](const std::string& sfen) {
    ShogiBoard b = BoardFromSfen(sfen);
    nnue::FeatureList<nnue::kMaxActivePolicy> f;
    nnue::PolicyFeatures(b, &f);
    return ToArray(f);
  });
  m.def("legal_moves", [](const std::string& sfen) {
    ShogiBoard b = BoardFromSfen(sfen);
    MoveList moves = b.GenerateLegalMoves();
    std::vector<std::string> out;
    for (int i = 0; i < moves.size(); ++i) out.push_back(moves[i].ToString());
    return out;
  });
  m.def("move_bucket", [](const std::string& sfen, const std::string& usi, bool see) {
    ShogiBoard b = BoardFromSfen(sfen);
    const Move m = Move::Parse(usi);
    return see ? nnue::MoveBucketSee(b, m) : nnue::MoveBucket(b, m);
  }, py::arg("sfen"), py::arg("usi"), py::arg("see") = true);
  m.def("move_tactical_mask", [](const std::string& sfen, const std::string& usi) {
    ShogiBoard b = BoardFromSfen(sfen);
    return static_cast<int32_t>(nnue::MoveTacticalMask(b, Move::Parse(usi)));
  }, py::arg("sfen"), py::arg("usi"), "24-bit MB4 tactical feature bitmask for one move");
  m.def("move_tactical_masks", [](const std::string& sfen, const std::vector<std::string>& usis) {
    ShogiBoard b = BoardFromSfen(sfen);
    const nnue::MoveBucketContext mb_ctx = nnue::MakeMoveBucketContext(b);
    const nnue::MoveTacticalContext tact_ctx = nnue::MakeMoveTacticalContext(b, mb_ctx);
    py::array_t<int32_t> out(static_cast<py::ssize_t>(usis.size()));
    auto r = out.mutable_unchecked<1>();
    for (size_t i = 0; i < usis.size(); ++i) {
      r(static_cast<py::ssize_t>(i)) =
          static_cast<int32_t>(nnue::MoveTacticalMask(b, mb_ctx, tact_ctx, Move::Parse(usis[i])));
    }
    return out;
  }, py::arg("sfen"), py::arg("usis"), "24-bit MB4 tactical feature bitmasks for a list of moves");
  m.def("see_good", [](const std::string& sfen, const std::string& usi) {
    return nnue::MoveSeeGood(BoardFromSfen(sfen), Move::Parse(usi));
  });
  m.def("move16", [](const std::string& usi) { return static_cast<int>(Move::Parse(usi).raw()); });
  m.def("packed_sfen", [](const std::string& sfen) {
    ShogiBoard b = BoardFromSfen(sfen);
    lczero::PackedSfen p;
    if (!b.ToPackedSfen(&p)) throw std::runtime_error("cannot pack");
    return py::bytes(reinterpret_cast<const char*>(p.data.data()), 32);
  });
  m.def("sfen_from_packed", [](const py::bytes& raw, int ply) {
    std::string s = raw;
    if (s.size() != 32) throw std::invalid_argument("packed sfen must be 32 bytes");
    lczero::PackedSfen p;
    std::memcpy(p.data.data(), s.data(), 32);
    ShogiBoard b;
    if (!b.SetFromPackedSfen(p, ply)) throw std::runtime_error("undecodable packed sfen");
    return b.ToSfen();
  }, py::arg("raw"), py::arg("ply") = 1);
  m.def("crc32c", [](const py::bytes& raw) {
    std::string s = raw;
    return nnue::Crc32c(s.data(), s.size());
  });
  m.def("value_batch_from_heads", [](const py::bytes& raw_heads) {
    EnsureInit();
    std::string_view sv(raw_heads);
    if (sv.size() % sizeof(data::RecordHead) != 0) {
      throw std::runtime_error("raw_heads length must be a multiple of 44 bytes");
    }
    const size_t n = sv.size() / sizeof(data::RecordHead);
    std::vector<int64_t> a_us, a_us_kp, a_us_off = {0};
    std::vector<int64_t> a_them, a_them_kp, a_them_off = {0};
    std::vector<int64_t> b, b_off = {0};
    std::vector<int64_t> b_slot, b_slot_off = {0};
    std::vector<int64_t> v_bucket(n);
    std::vector<float> score(n);
    a_us.reserve(n * 40);
    a_us_kp.reserve(n * 40);
    a_them.reserve(n * 40);
    a_them_kp.reserve(n * 40);
    b.reserve(n * 140);
    b_slot.reserve(n * 42);
    {
      py::gil_scoped_release release;
      ShogiBoard board;
      nnue::FeatureList<nnue::kMaxActiveA> fa;
      nnue::FeatureList<nnue::kMaxActiveB> fb;
      for (size_t i = 0; i < n; ++i) {
        data::RecordHead rh;
        std::memcpy(&rh, sv.data() + i * sizeof(data::RecordHead), sizeof(rh));
        lczero::PackedSfen packed;
        std::memcpy(packed.data.data(), rh.sfen, 32);
        if (!board.SetFromPackedSfen(packed, std::max<int>(1, rh.game_ply))) {
          throw std::runtime_error("undecodable packed sfen in value_batch_from_heads");
        }
        const lczero::Color stm = board.side_to_move();
        v_bucket[i] = nnue::ValueBucket(board);
        nnue::GroupAFeatures(board, stm, &fa);
        for (int f = 0; f < fa.n; ++f) {
          a_us.push_back(fa.idx[f]);
          a_us_kp.push_back(nnue::KPrelIndex(fa.idx[f]));
        }
        a_us_off.push_back(static_cast<int64_t>(a_us.size()));
        nnue::GroupAFeatures(board, ~stm, &fa);
        for (int f = 0; f < fa.n; ++f) {
          a_them.push_back(fa.idx[f]);
          a_them_kp.push_back(nnue::KPrelIndex(fa.idx[f]));
        }
        a_them_off.push_back(static_cast<int64_t>(a_them.size()));
        const int n_slots = nnue::GroupBFeatures(board, &fb);
        b.insert(b.end(), fb.idx, fb.idx + fb.n);
        b_off.push_back(static_cast<int64_t>(b.size()));
        b_slot.insert(b_slot.end(), fb.idx, fb.idx + n_slots);
        b_slot_off.push_back(static_cast<int64_t>(b_slot.size()));
        score[i] = static_cast<float>(rh.score);
      }
    }
    py::dict d;
    d["n"] = static_cast<int64_t>(n);
    d["a_us_idx"] = Vec(a_us);
    d["a_us_kp"] = Vec(a_us_kp);
    d["a_us_off"] = Vec(a_us_off);
    d["a_them_idx"] = Vec(a_them);
    d["a_them_kp"] = Vec(a_them_kp);
    d["a_them_off"] = Vec(a_them_off);
    d["b_idx"] = Vec(b);
    d["b_off"] = Vec(b_off);
    d["b_slot_idx"] = Vec(b_slot);
    d["b_slot_off"] = Vec(b_slot_off);
    d["v_bucket"] = Vec(v_bucket);
    d["score"] = Vec(score);
    return d;
  }, "Fast ValueNet-only featurization directly from packed 44-byte RecordHead bytes");
  m.def("write_net", &WriteNet, py::arg("path"), py::arg("kind"), py::arg("l1"), py::arg("l2"),
        py::arg("l3"), py::arg("qa"), py::arg("qb"), py::arg("q_pst"), py::arg("see"),
        py::arg("tensors"),
        "Write a JHBR5 .nn file (header fields + dict of name -> numpy array)");

  py::class_<BatchReader>(m, "BatchReader")
      .def(py::init<std::vector<std::string>, int, int, uint64_t, bool, bool, bool, bool>(),
           py::arg("paths"), py::arg("batch_size"), py::arg("shuffle_buffer") = 100000,
           py::arg("seed") = 1, py::arg("require_dist") = false, py::arg("see") = true,
           py::arg("loop") = false, py::arg("move_fallback") = false)
      .def("next", &BatchReader::Next, "Next batch as a dict of numpy arrays, or None")
      .def_property_readonly("records_read", &BatchReader::records_read);

  py::class_<PyRecordWriter>(m, "RecordWriter")
      .def(py::init<const std::string&>())
      .def("write", &PyRecordWriter::Write, py::arg("sfen"), py::arg("score"), py::arg("move"),
           py::arg("ply"), py::arg("result"), py::arg("dist") = std::vector<std::pair<std::string, int>>{},
           py::arg("flags") = 0, py::arg("plies_left") = 0)
      .def("close", &PyRecordWriter::Close)
      .def_property_readonly("written", &PyRecordWriter::written);
}
