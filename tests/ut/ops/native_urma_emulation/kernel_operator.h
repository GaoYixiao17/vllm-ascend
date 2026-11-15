// SPDX-License-Identifier: Apache-2.0
// CPU-only shim for executing the real native kernel bodies. It does not model
// device caches, scheduling or timing; those require A5 acceptance. The epoch
// check below only approximates scalar-UB -> MTE3 publication requirements.
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#define __global__
#define __aicore__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(...)
using GM_ADDR = unsigned char*;
namespace AscendC {
inline unsigned block_index = 0, block_count = 1;
// Count strided-loop advances for traversal contracts, not device timing.
inline uint64_t block_count_reads = 0;
inline unsigned GetBlockIdx() { return block_index; }
inline unsigned GetBlockNum() {
  ++block_count_reads;
  return block_count;
}
enum class TPosition { VECCALC };
enum class CacheLine { SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
constexpr int PIPE_ALL = 0;
inline uint64_t scalar_ub_epoch = 0, published_ub_epoch = 0;
template <int>
inline void PipeBarrier() {
  published_ub_epoch = scalar_ub_epoch;
}
template <class T>
struct GlobalTensor {
  T* data = nullptr;
  void SetGlobalBuffer(T* pointer, size_t) { data = pointer; }
};
template <class T>
struct LocalTensor {
  T* data;
  std::shared_ptr<uint64_t> scalar_write_epoch;
  T GetValue(size_t index) const { return data[index]; }
  void SetValue(size_t index, T value) {
    data[index] = value;
    *scalar_write_epoch = ++scalar_ub_epoch;
  }
  LocalTensor operator[](size_t offset) const { return {data + offset, scalar_write_epoch}; }
};
template <TPosition>
struct TBuf {
  std::vector<uint64_t> storage;
  std::shared_ptr<uint64_t> scalar_write_epoch = std::make_shared<uint64_t>(0);
  template <class T>
  LocalTensor<T> Get() {
    return {reinterpret_cast<T*>(storage.data()), scalar_write_epoch};
  }
};
struct TPipe {
  template <TPosition P>
  void InitBuffer(TBuf<P>& buffer, size_t bytes) {
    buffer.storage.resize((bytes + 7) / 8);
  }
};
template <class T, CacheLine, DcciDst>
inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}
template <class T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, size_t n) {
  assert(*src.scalar_write_epoch <= published_ub_epoch &&
         "scalar UB writes need a pipeline barrier before UB-to-GM DataCopy");
  std::memcpy(dst.data, src.data, n * sizeof(T));
}
template <class T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, size_t n) {
  std::memcpy(dst.data, src.data, n * sizeof(T));
}
// The test owns the SQ/CQ model. Doorbells execute real encoded WQEs, rather
// than recreating logical descriptor generation or completion publication.
inline void (*doorbell)(uint32_t, uint32_t*) = nullptr;
inline void st_dev(uint32_t value, uint32_t* pointer, unsigned) {
  *pointer = value;
  if (doorbell) doorbell(value, pointer);
}
}  // namespace AscendC
