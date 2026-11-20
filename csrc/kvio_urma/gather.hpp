// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace native_urma {
// Passed by value to both gather kernels; all fields occupy one ABI word.
struct GatherCall {
  uint64_t params, slots, sources, logical_io, logical_error, ready_template;
  uint64_t ready, physical_table, counters;
  uint64_t key_mr, value_mr, key_base, value_base, key_bytes, value_bytes;
  uint64_t logical_capacity, ready_words, table_words, control;
};
static_assert(sizeof(GatherCall) == 19 * sizeof(uint64_t), "logical gather argument layout changed");

struct GatherDescriptor {
  int64_t mr, offset, bytes, remote;
  int32_t error;
};

#ifndef KVIO_GATHER_INLINE
  #define KVIO_GATHER_INLINE inline
#endif

KVIO_GATHER_INLINE int32_t gather_plan_error(const GatherCall& call, int64_t count, int64_t overflow,
                                             int32_t logical_error, int32_t previous, uint64_t capacity) {
  if (previous) return previous;
  if (count < 0 || uint64_t(count) > call.logical_capacity) return -53;
  if (uint64_t(count) > capacity / (call.value_bytes ? 2 : 1)) return -54;
  if (logical_error) return logical_error;
  return overflow ? -54 : 0;
}

KVIO_GATHER_INLINE GatherDescriptor gather_descriptor(const GatherCall& call, uint64_t index, int64_t slot,
                                                      int64_t source) {
  const bool value = call.value_bytes && (index & 1);
  const uint64_t width = value ? call.value_bytes : call.key_bytes;
  const uint64_t base = value ? call.value_base : call.key_base;
  constexpr uint64_t limit = INT64_MAX;
  if (slot < 0 || source < 0 || !width || width > limit || base > limit || uint64_t(slot) > limit / width ||
      uint64_t(source) > (limit - base) / width)
    return {0, 0, 0, 0, -53};
  const uint64_t mr = value ? call.value_mr : call.key_mr;
  if (mr > limit) return {0, 0, 0, 0, -53};
  return {int64_t(mr), int64_t(uint64_t(slot) * width), int64_t(width), int64_t(base + uint64_t(source) * width), 0};
}
}  // namespace native_urma
