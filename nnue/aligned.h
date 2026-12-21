#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace jhbr5::nnue {

namespace detail {

inline void* AlignedAlloc64(size_t bytes) {
#if defined(_WIN32)
  return _aligned_malloc(bytes, 64);
#else
  return std::aligned_alloc(64, bytes);
#endif
}

inline void AlignedFree(void* ptr) {
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

}  // namespace detail

// 64-byte aligned, zero-initialised heap array.
template <typename T>
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  explicit AlignedBuffer(size_t count) { Allocate(count); }
  ~AlignedBuffer() { detail::AlignedFree(data_); }
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;
  AlignedBuffer(AlignedBuffer&& o) noexcept : data_(o.data_), count_(o.count_) {
    o.data_ = nullptr;
    o.count_ = 0;
  }
  AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
    if (this != &o) {
      detail::AlignedFree(data_);
      data_ = o.data_;
      count_ = o.count_;
      o.data_ = nullptr;
      o.count_ = 0;
    }
    return *this;
  }

  void Allocate(size_t count) {
    detail::AlignedFree(data_);
    data_ = nullptr;
    count_ = count;
    const size_t bytes = ((count * sizeof(T)) + 63) / 64 * 64;
    const size_t alloc_bytes = bytes == 0 ? 64 : bytes;
    data_ = static_cast<T*>(detail::AlignedAlloc64(alloc_bytes));
    if (!data_) {
      count_ = 0;
      throw std::bad_alloc();
    }
    std::memset(data_, 0, alloc_bytes);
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
