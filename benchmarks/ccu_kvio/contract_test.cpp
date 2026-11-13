#include "contract.hpp"
#include <cassert>
#include <vector>
int main() {
    using namespace ccu_kvio;
    for (uint32_t n : {1u, 4u, 16u}) {
        for (uint64_t bytes : {1ull, 127ull, 4096ull, 1048576ull}) {
            auto size = region_size(n, bytes);
            std::vector<uint8_t> data(size, 0xA5);
            for (uint32_t i = 0; i < n; ++i) {
                auto start = offset(i,bytes);
                assert(start >= kGuard && start + bytes + kGuard <= size);
                for (uint64_t j = 0; j < bytes; ++j) data[start+j] = pattern(j,1);
            }
            for (uint32_t i = 0; i < n; ++i) {
                auto start=offset(i,bytes);
                for (uint64_t j=0;j<kGuard;++j) {
                    assert(data[start-kGuard+j]==0xA5);
                    assert(data[start+bytes+j]==0xA5);
                }
            }
        }
    }
    for (auto n : {0u,17u,UINT32_MAX}) {
        bool rejected=false;
        try { region_size(n,1); } catch (const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
    for (uint64_t b : std::vector<uint64_t>{0,1048577,UINT64_MAX}) {
        bool rejected=false;
        try { region_size(1,b); } catch (const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
    assert(pattern(1,1)!=pattern(1,2));
}
