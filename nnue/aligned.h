#pragma once

#include <sys/mman.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>

namespace jhbr5::nnue {

// 64-byte aligned, zero-initialised heap array.
template <typename T>
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  explicit AlignedBuffer(size_t count) { Allocate(count); }
  ~AlignedBuffer() { std::free(data_); }
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;
  AlignedBuffer(AlignedBuffer&& o) noexcept : data_(o.data_), count_(o.count_) {
    o.data_ = nullptr;
    o.count_ = 0;
  }
  AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
    if (this != &o) {
      std::free(data_);
      data_ = o.data_;
      count_ = o.count_;
      o.data_ = nullptr;
      o.count_ = 0;
    }
    return *this;
  }

  // Large buffers (the NNUE weight tables) are 2 MB aligned and advised as
  // transparent huge pages: row fetches are random over hundreds of MB, so
  // 4 KB pages cost a TLB miss per row. THP mode is usually `madvise`, hence
  // the explicit advice. Failure is harmless (plain 4 KB pages).
  static constexpr size_t kHugePage = 2u << 20;

  void Allocate(size_t count) {
    std::free(data_);
    count_ = count;
    size_t bytes = ((count * sizeof(T)) + 63) / 64 * 64;
    if (bytes == 0) bytes = 64;
    const bool huge = bytes >= kHugePage;
    if (huge) bytes = (bytes + kHugePage - 1) / kHugePage * kHugePage;
    data_ = static_cast<T*>(std::aligned_alloc(huge ? kHugePage : 64, bytes));
    if (!data_) throw std::bad_alloc();
#ifndef JHBR5_DISABLE_HUGEPAGE      // -DJHBR5_DISABLE_HUGEPAGE builds the A/B control
    if (huge) ::madvise(data_, bytes, MADV_HUGEPAGE);
#endif
    std::memset(data_, 0, bytes);
  }

  T* data() { return data_; }
  const T* data() const { return data_; }
  size_t size() const { return count_; }
  T& operator[](size_t i) { return data_[i]; }
  const T& operator[](size_t i) const { return data_[i]; }

 private:
  T* data_ = nullptr;
  size_t count_ = 0;
};

}  // namespace jhbr5::nnue
