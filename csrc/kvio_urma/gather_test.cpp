// SPDX-License-Identifier: Apache-2.0
#include "gather.hpp"
#include <cassert>
#include <cstddef>

using namespace native_urma;
int main() {
  static_assert(offsetof(GatherCall, control) == 18 * sizeof(uint64_t));
  GatherCall call{};
  call.key_mr = 3;
  call.value_mr = 7;
  call.key_base = uint64_t(1) << 40;
  call.value_base = uint64_t(1) << 41;
  call.key_bytes = 1024;
  call.value_bytes = 128;
  assert(gather_plan_error(call, -1, 0, 0, 0, 8192) == -53);
  call.logical_capacity = 4096;
  assert(gather_plan_error(call, 4097, 0, 0, 0, 8192) == -53);
  assert(gather_plan_error(call, 65, 0, -53, -99, 8192) == -99);
  assert(gather_plan_error(call, 65, 0, -53, 0, 64) == -54);
  assert(gather_plan_error(call, 65, 1, -53, 0, 8192) == -53);
  assert(gather_plan_error(call, 65, 1, 0, 0, 8192) == -54);
  for (uint64_t index = 0; index < 4096; ++index) {
    const bool value = index & 1;
    auto d = gather_descriptor(call, index, index / 2 + 9, index / 2 + 17);
    const uint64_t width = value ? 128 : 1024;
    assert(!d.error && d.mr == (value ? 7 : 3));
    assert(d.offset == int64_t((index / 2 + 9) * width));
    assert(d.bytes == int64_t(width));
    assert(d.remote == int64_t((value ? call.value_base : call.key_base) + (index / 2 + 17) * width));
  }
  call.value_bytes = 0;
  assert(gather_descriptor(call, 1, 4, 5).mr == 3);
  assert(gather_descriptor(call, 0, -1, 5).error == -53);
  assert(gather_descriptor(call, 0, 4, -1).error == -53);
  assert(gather_descriptor(call, 0, INT64_MAX, 0).error == -53);
  assert(gather_descriptor(call, 0, 0, INT64_MAX).error == -53);
  call.key_base = uint64_t(INT64_MAX) - 10;
  assert(gather_descriptor(call, 0, 0, 1).error == -53);
  call.key_bytes = 0;
  assert(gather_descriptor(call, 0, 0, 0).error == -53);
}
