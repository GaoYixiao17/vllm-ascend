// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace native_urma {
// Immutable per-launch scalar arguments; all fields are ABI words.
struct FusedCall {
  uint64_t params, query, prefix, table, membership, key, value, ready;
  uint64_t hostK, hostV, hostPages, pageSize, kBytes, vBytes;
  uint64_t hotTokens, rows, columns, control, keyMr, valueMr;
};
static_assert(sizeof(FusedCall) == 20 * sizeof(uint64_t));
}
