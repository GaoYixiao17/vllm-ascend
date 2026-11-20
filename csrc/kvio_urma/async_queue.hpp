// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include "transport.hpp"
namespace native_urma {
#if defined(__CCE_AICORE__)
  #define QUEUE_INLINE __aicore__ inline
#else
  #define QUEUE_INLINE inline
#endif
// CQE entry_idx is a SQ base-block position, not a CQ consumer position.
// Bounded outstanding work removes ring-wrap ambiguity.
QUEUE_INLINE bool retire_checkpoint(uint32_t entry, uint32_t produced, uint32_t& retired) {
  const uint32_t active = produced - retired;
  const uint32_t covered = ((entry - retired) & (kRingDepth - 1)) + 1;
  if (!active || active > kMaxInflight || covered > active) return false;
  retired += covered;
  return true;
}
QUEUE_INLINE bool valid_fused_config(uint32_t interval, uint32_t inflight, uint32_t window) {
  return interval && interval <= window && !(interval & (interval - 1)) && inflight >= window &&
         inflight <= kMaxInflight;
}
// Inputs are bounded by the validated staging window. Enumerate only the
// selected completion checkpoints, including an incomplete final group.
QUEUE_INLINE uint32_t checkpoint_count(uint32_t pending, uint32_t interval) {
  return (pending + interval - 1) / interval;
}
QUEUE_INLINE uint32_t checkpoint_index(uint32_t ordinal, uint32_t pending, uint32_t interval) {
  const uint32_t end = (ordinal + 1) * interval;
  return (end < pending ? end : pending) - 1;
}
#undef QUEUE_INLINE
}  // namespace native_urma
