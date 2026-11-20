// SPDX-License-Identifier: Apache-2.0
#include "allocation_registry.hpp"
#include <cassert>
#include <string>
using namespace native_urma;
int main() {
  unsigned registered = 0, unregistered = 0;
  bool fail_query = false, fail_register = false, fail_unregister = false;
  auto query = [&](uint64_t pointer) {
    if (fail_query) throw std::runtime_error("query failed");
    return pointer < 8192 ? Region{4096, 4096} : Region{8192, 8192};
  };
  auto reg = [&](const Region&) -> void* {
    if (fail_register) throw std::runtime_error("registration failed");
    return reinterpret_cast<void*>(uintptr_t(++registered));
  };
  auto unreg = [&](void*) {
    if (fail_unregister) throw std::runtime_error("unregistration failed");
    ++unregistered;
  };
  AllocationRegistry registry(0, query, reg, unreg);
  registry.acquire({4128, 576});
  registry.acquire({6144, 1024});
  assert(registered == 1 && registry.logical_count() == 2 && registry.physical_count() == 1);
  assert(registry.references({0, 4096, 4096}) == 2 && registry.registered_bytes() == 4096);
  registry.acquire({8192, 4096});
  assert(registered == 2 && registry.registered_bytes() == 12288);
  auto reject = [&](Region region) {
    auto before = registered;
    bool rejected = false;
    try {
      registry.acquire(region);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    assert(rejected && before == registered);
  };
  reject({8191, 2});  // No blind outward alignment across allocation boundaries.
  reject({0, 32});
  reject({4096, 0});
  reject({UINT64_MAX - 4, 8});
  fail_query = true;
  reject({4096, 32});
  fail_query = false;
  AllocationRegistry second(1, query, reg, unreg);
  fail_register = true;
  try {
    second.acquire({4096, 32});
    assert(false);
  } catch (const std::runtime_error&) {
  }
  assert(second.physical_count() == 0);
  fail_register = false;
  second.acquire({4096, 32});  // Separate device/context has separate ownership.
  assert(registered == 3);
  fail_unregister = true;
  try {
    registry.close();
    assert(false);
  } catch (const std::runtime_error&) {
  }
  assert(registry.physical_count() == 2 && registry.logical_count() == 3 && !unregistered);
  fail_unregister = false;
  registry.close();
  registry.close();
  assert(unregistered == 2 && registry.physical_count() == 0 && registry.logical_count() == 0);
  second.close();
  assert(unregistered == 3);
  registry.acquire({4096, 576});
  registry.close();
  assert(registered == 4 && unregistered == 4);  // Close/rebuild is balanced.
}
