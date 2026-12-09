// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "transport.hpp"
#include "wire.hpp"
namespace native_urma {
#if defined(__CCE_AICORE__)
  #define GATHER_INLINE __aicore__ inline
#else
  #define GATHER_INLINE inline
#endif
struct GatherPlaneView {
  uint64_t local = 0, remote = 0, slots = 0, sources = 0;
  uint32_t width = 0;
};
GATHER_INLINE bool make_gather_plane(const Region& region, uint64_t remote, uint64_t remote_bytes, uint64_t base,
                                     uint64_t width, uint64_t hot_tokens, uint64_t host_tokens,
                                     GatherPlaneView& plane) {
  if (!width || width > minimal_urma::kMaxReadBytes || width > region.bytes || base > remote_bytes ||
      width > remote_bytes - base || !region.address || remote > UINT64_MAX - base)
    return false;
  plane.local = region.address;
  plane.remote = remote + base;
  plane.width = uint32_t(width);
  const uint64_t slots = region.bytes / width;
  const uint64_t sources = (remote_bytes - base) / width;
  plane.slots = hot_tokens < slots ? hot_tokens : slots;
  plane.sources = host_tokens < sources ? host_tokens : sources;
  return plane.slots && plane.sources;
}
struct GatherWqeFields {
  uint64_t local, remote;
  uint32_t control, bytes;
};
GATHER_INLINE GatherWqeFields gather_wqe_fields(const GatherPlaneView& plane, uint64_t slot, uint64_t source,
                                                uint32_t sequence) {
  /* Match the transfer<Logical> fix: sqeBbIdx carries the full 16-bit PI
   * (hcomm u16 counter; never rewound at the SQ ring), while the owner bit
   * flips per physical SQ ring wrap. The fused gather's old mod-4096 PI was
   * the true source of the G>=15 -67072 (REM_UNSUPPORTED_REQ) at per-lane
   * produced==kSqDepth: the rewound sqeBbIdx read as PI regression. */
  return {plane.local + slot * plane.width, plane.remote + source * plane.width,
          (sequence & kPiMask) | (1u << 29) | ((1u ^ ((sequence >> 16) & 1u)) << 31), plane.width};
}
#undef GATHER_INLINE
}  // namespace native_urma
