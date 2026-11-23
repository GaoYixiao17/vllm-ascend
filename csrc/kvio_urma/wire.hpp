#pragma once
#include <stdint.h>

namespace minimal_urma {
// Deployed A5/Host endpoints report max_read_size and max_write_size
// of 256 MiB. Revalidate these one-sided limits on other platforms.
constexpr uint32_t kMaxReadBytes = 256u * 1024 * 1024;
constexpr uint32_t kMaxWriteBytes = 256u * 1024 * 1024;
#if defined(__CCE_AICORE__)
#define MINIMAL_URMA_INLINE __aicore__ inline
#else
#define MINIMAL_URMA_INLINE inline
#endif
// Wire layout cross-checked against installed CANN UdmaSqe and the public
// openEuler UMDK udma_jfs_sqe_ctl / udma_u_jfc_cqe (MIT licensed provider).
struct alignas(64) Wqe {
  uint32_t word[16];
};
static_assert(sizeof(Wqe) == 64);
struct Request {
  uint64_t local, remote;
  uint32_t bytes, local_token, remote_token, remote_segment, tpn;
  uint32_t eid[4];
  uint16_t pi;
  uint8_t owner, read, token_enabled;
  uint8_t completion = 1, fence = 0;
};
MINIMAL_URMA_INLINE uint32_t request_bytes(uint64_t remaining, bool read) {
  const uint32_t limit = read ? kMaxReadBytes : kMaxWriteBytes;
  return remaining > limit ? limit : static_cast<uint32_t>(remaining);
}
MINIMAL_URMA_INLINE bool valid(const Request& r) {
  return r.bytes > 0 &&
         r.bytes <= (r.read ? kMaxReadBytes : kMaxWriteBytes) &&
         r.tpn <= 0xffffff && r.remote_segment <= 0xfffff && r.local &&
         r.remote && r.local <= UINT64_MAX - r.bytes &&
         r.remote <= UINT64_MAX - r.bytes && r.owner <= 1 && r.read <= 1 &&
         r.token_enabled <= 1 && r.completion <= 1 && r.fence <= 1;
}
MINIMAL_URMA_INLINE Wqe encode(const Request& r) {
  Wqe w{};
  // Complete-enable and READ fence are explicit; legacy callers signal every WR.
  w.word[0] = r.pi | (uint32_t(r.fence) << 19) | (uint32_t(r.completion) << 21) | (uint32_t(r.token_enabled) << 28) |
              (1u << 29) | (uint32_t(r.owner) << 31);
  w.word[1] = uint32_t(r.read ? 6 : 3) << 8;
  w.word[2] = r.tpn | (1u << 24);
  w.word[3] = r.remote_segment;
  for (unsigned i = 0; i < 4; ++i) w.word[4 + i] = r.eid[i];
  w.word[8] = r.remote_token;
  w.word[10] = uint32_t(r.remote);
  w.word[11] = uint32_t(r.remote >> 32);
  w.word[12] = r.bytes;
  w.word[13] = r.local_token;
  w.word[14] = uint32_t(r.local);
  w.word[15] = uint32_t(r.local >> 32);
  return w;
}
MINIMAL_URMA_INLINE bool complete(uint32_t dw0, uint32_t ci,
                                  uint32_t depth_shift) {
  return (((dw0 >> 2) & 1) ^ ((ci >> depth_shift) & 1)) != 0;
}
MINIMAL_URMA_INLINE uint32_t status(uint32_t dw0) { return dw0 >> 24; }
MINIMAL_URMA_INLINE uint32_t substatus(uint32_t dw0) {
  return (dw0 >> 16) & 255;
}
#undef MINIMAL_URMA_INLINE
}  // namespace minimal_urma
