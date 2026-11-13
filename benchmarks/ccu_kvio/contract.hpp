#pragma once
#include <cstdint>
#include <stdexcept>

namespace ccu_kvio {
constexpr uint32_t kCapacity = 16;
constexpr uint64_t kGuard = 64;
inline uint64_t region_size(uint32_t count, uint64_t bytes) {
    if (!count || count > kCapacity || !bytes || bytes > 1024 * 1024)
        throw std::invalid_argument("count must be 1..16 and bytes 1..1048576");
    return count * (bytes + 2 * kGuard);
}
inline uint64_t offset(uint32_t index, uint64_t bytes) {
    return index * (bytes + 2 * kGuard) + kGuard;
}
inline uint8_t pattern(uint64_t index, uint32_t generation) {
    return static_cast<uint8_t>((index * 17 + generation * 29) & 255);
}
}  // namespace ccu_kvio
