// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <torch/library.h>

// Context ownership and transport registration live in urma_context.cpp.
void register_urma_gather(torch::Library& ops);
