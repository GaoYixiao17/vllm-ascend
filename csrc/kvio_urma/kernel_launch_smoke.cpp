// SPDX-License-Identifier: Apache-2.0
// Minimal AIVEC kernel-launch smoke: register kernel.o via rtDevBinaryRegister
// and launch kvio_urma_transfer_v5 with hand-built Params. No URMA, no server.
//  - Stage A: n=0 (early return, exercises prologue + global reads)
//  - Stage B: n=1 (exercises TPipe/UB SQE staging — the aivec-271 suspect)
#include <acl/acl.h>
#include <runtime/kernel.h>
#include <runtime/rt.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "transport.hpp"
using namespace native_urma;

#define CHECK(x)                                                              \
  do {                                                                        \
    auto _rc = (x);                                                           \
    if (_rc != ACL_SUCCESS) {                                                 \
      std::fprintf(stderr, "FAIL %s rc=%d\n", #x, int(_rc));                  \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s kernel.o device\n", argv[0]);
    return 2;
  }
  const int device = std::atoi(argv[2]);
  std::fprintf(stderr, "step: set device %d\n", device);
  CHECK(aclrtSetDevice(device));
  std::fprintf(stderr, "step: device ok\n");
  aclrtStream stream = nullptr;
  CHECK(aclrtCreateStream(&stream));

  // Read the AIVEC ELF.
  std::ifstream binary(argv[1], std::ios::binary);
  if (!binary) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
  std::vector<char> image((std::istreambuf_iterator<char>(binary)),
                          std::istreambuf_iterator<char>());
  rtDevBinary_t desc{};
  desc.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
  desc.data = image.data();
  desc.length = image.size();
  rtBinHandle bin = nullptr;
  CHECK(rtDevBinaryRegister(&desc, &bin));
  int transfer_stub = 0, finish_stub = 0;
  CHECK(rtFunctionRegister(bin, &transfer_stub, "kvio_urma_transfer_v5",
                           "kvio_urma_transfer_v5", 0));
  CHECK(rtFunctionRegister(bin, &finish_stub, "kvio_urma_finish_v5",
                           "kvio_urma_finish_v5", 0));
  std::printf("kernel registered (elf %zu bytes)\n", image.size());

  // Device buffers.
  void *params_d = nullptr, *queue_d = nullptr, *error_d = nullptr,
       *latch_d = nullptr, *count_d = nullptr, *region_d = nullptr,
       *ids_d = nullptr, *off_d = nullptr, *len_d = nullptr, *rem_d = nullptr,
       *wait_d = nullptr, *sq_d = nullptr, *cq_d = nullptr;
  const unsigned kQueueBytes = sizeof(Queue) * kMaxAivs;
  CHECK(aclrtMalloc(&params_d, sizeof(Params), ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&queue_d, kQueueBytes, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&error_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&latch_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&count_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&region_d, sizeof(Region) * 8, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&ids_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&off_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&len_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&rem_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&wait_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  // Every lane needs a valid Queue: a lane that indexes past the initialized
  // entries dereferences NULL rings/doorbells and faults with aivec-271.
  const unsigned kRingBytes = 64 * kRingDepth;
  CHECK(aclrtMalloc(&sq_d, kRingBytes * kMaxAivs, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMalloc(&cq_d, kRingBytes * kMaxAivs, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMemset(queue_d, kQueueBytes, 0, kQueueBytes));
  CHECK(aclrtMemset(sq_d, kRingBytes * kMaxAivs, 0, kRingBytes * kMaxAivs));
  CHECK(aclrtMemset(cq_d, kRingBytes * kMaxAivs, 0, kRingBytes * kMaxAivs));
  {
    std::vector<Queue> queues(kMaxAivs);
    const uint64_t sq_base = reinterpret_cast<uint64_t>(sq_d);
    const uint64_t cq_base = reinterpret_cast<uint64_t>(cq_d);
    for (unsigned lane = 0; lane < kMaxAivs; ++lane) {
      queues[lane].sq = sq_base + lane * kRingBytes;
      queues[lane].cq = cq_base + lane * kRingBytes;
      queues[lane].sq_db = sq_base + lane * kRingBytes + 32 * 64;
      queues[lane].cq_db = cq_base + lane * kRingBytes + 32 * 64;
      queues[lane].sequence = 0;
    }
    CHECK(aclrtMemcpy(queue_d, kQueueBytes, queues.data(), kQueueBytes,
                      ACL_MEMCPY_HOST_TO_DEVICE));
  }

  // One dummy region: a 4 KB device buffer registered as source memory.
  void *buf_d = nullptr;
  CHECK(aclrtMalloc(&buf_d, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK(aclrtMemset(buf_d, 4096, 0xA5, 4096));
  Region regions[1] = {};
  regions[0].address = reinterpret_cast<uint64_t>(buf_d);
  regions[0].bytes = 4096;
  CHECK(aclrtMemcpy(region_d, sizeof(regions), regions, sizeof(regions),
                    ACL_MEMCPY_HOST_TO_DEVICE));

  // Bisect grid: each stage varies one axis away from the passing stage B
  // (lanes=1, n=1, GET, window=1). Stage C reproduces the e2e crash.
  struct Stage {
    int64_t n;
    uint32_t lanes, window, capacity, read;
    const char* name;
  };
  const Stage stages[] = {
      /*A*/ {0, 1, 1, 64, 1, "n=0"},
      /*B*/ {1, 1, 1, 64, 1, "GET n=1"},
      /*C*/ {64, 8, 16, 4096, 0, "PUT n=64 lanes=8 win=16 (e2e shape)"},
      /*D*/ {64, 1, 16, 4096, 0, "PUT n=64 lanes=1 win=16"},
      /*E*/ {1, 8, 1, 4096, 0, "PUT n=1 lanes=8 win=1"},
      /*F*/ {64, 8, 16, 4096, 1, "GET n=64 lanes=8 win=16"},
      /*G*/ {64, 8, 1, 4096, 1, "GET n=64 lanes=8 win=1"},
      /*H*/ {8, 8, 16, 4096, 1, "GET n=8 lanes=8 win=16"},
      /*I*/ {1, 8, 16, 4096, 1, "GET n=1 lanes=8 win=16"},
      /*J*/ {8, 8, 1, 4096, 1, "GET n=8 lanes=8 win=1"},
      /*K*/ {2, 8, 1, 4096, 1, "GET n=2 lanes=8 win=1"},
      /*L*/ {8, 2, 1, 4096, 1, "GET n=8 lanes=2 win=1"},
      /*M*/ {5000, 8, 16, 65536, 0, "PUT n=5000 lanes=8 win=16 capacity=65536 (e2e scale)"},
      /*N*/ {100, 8, 16, 65536, 0, "PUT n=100 lanes=8 win=16 capacity=65536"},
      /*O*/ {33000, 8, 16, 65536, 0, "PUT n=33000 lanes=8 win=16 (SQ wrap past 4096/lane)"},
  };
  const int only = argc > 3 ? std::atoi(argv[3]) : -1;  // run a single stage
  for (int stage = 0; stage < int(sizeof(stages) / sizeof(stages[0])); ++stage) {
    if (only >= 0 && stage != only) continue;
    const int64_t n = stages[stage].n;
    const uint32_t lanes = stages[stage].lanes;
    const uint32_t window = stages[stage].window;
    const uint32_t capacity = stages[stage].capacity;
    int64_t count[2] = {n, 0};
    int32_t zero = 0;
    Params p = {};
    p.queues = reinterpret_cast<uint64_t>(queue_d);
    p.regions = reinterpret_cast<uint64_t>(region_d);
    p.count = reinterpret_cast<uint64_t>(count_d);
    p.mr_ids = reinterpret_cast<uint64_t>(ids_d);
    p.offsets = reinterpret_cast<uint64_t>(off_d);
    p.lengths = reinterpret_cast<uint64_t>(len_d);
    p.remotes = reinterpret_cast<uint64_t>(rem_d);
    p.error = reinterpret_cast<uint64_t>(error_d);
    p.wait = reinterpret_cast<uint64_t>(wait_d);
    p.latch = reinterpret_cast<uint64_t>(latch_d);
    p.remote = reinterpret_cast<uint64_t>(buf_d);
    p.remote_bytes = 4096 * 80;
    p.segment = 0;
    p.tpn = 141;
    p.capacity = capacity;
    p.region_count = 1;
    p.lanes = lanes;
    p.read = stages[stage].read;
    p.window = window;
    p.completion_interval = 16;
    p.max_inflight = 2048;
    // Per-lane queues were wired once above; nothing to refresh per stage.
    int64_t ids[64], offs[64], lens[64], rems[64];
    for (int i = 0; i < 64; ++i) {
      ids[i] = 0;
      offs[i] = 0;
      lens[i] = 4096;
      rems[i] = uint64_t(i) * 4096;
    }
    CHECK(aclrtMemcpy(ids_d, sizeof(ids), ids, sizeof(ids), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(off_d, sizeof(offs), offs, sizeof(offs), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(len_d, sizeof(lens), lens, sizeof(lens), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(rem_d, sizeof(rems), rems, sizeof(rems), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(count_d, sizeof(count), count, sizeof(count), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(error_d, 4096, &zero, sizeof(zero), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(latch_d, 4096, &zero, sizeof(zero), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(params_d, sizeof(p), &p, sizeof(p), ACL_MEMCPY_HOST_TO_DEVICE));

    void* args[] = {params_d};
    std::fprintf(stderr, "stage %c %s launching\n", 'A' + stage, stages[stage].name);
    CHECK(rtKernelLaunch(&transfer_stub, lanes, args, sizeof(args), nullptr, stream));
    CHECK(aclrtSynchronizeStream(stream));
    int32_t error = -99;
    CHECK(aclrtMemcpy(&error, sizeof(error), error_d, sizeof(error),
                      ACL_MEMCPY_DEVICE_TO_HOST));
    std::fprintf(stderr, "stage %c %s: done, kernel error=%d\n", 'A' + stage,
                 stages[stage].name, error);
  }
  std::fprintf(stderr, "SMOKE_PASS\n");
  return 0;
}
