// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <iostream>
#include <utility>
#include "../../../../csrc/kvio_urma/kernel.cpp"

struct Ring {
  std::vector<uint32_t> sq, cq;
  uint32_t sq_db = 0, cq_db = 0, produced = 16380;
  Ring() : sq(kRingDepth * 16), cq(kRingDepth * 16) {}
};
static std::vector<Ring>* active_rings;
static bool cq_error = false;
static uint64_t posted_wqes = 0;

static void execute_wqes(uint32_t value, uint32_t* pointer) {
  for (auto& ring : *active_rings) {
    if (pointer != &ring.sq_db) continue;
    while ((ring.produced & 0xffffff) != value) {
      const auto index = ring.produced & (kRingDepth - 1);
      const auto w = ring.sq.data() + index * 16;
      assert((w[0] >> 31) == (1u ^ ((ring.produced >> 14) & 1)));
      assert(((w[1] >> 8) & 255) == 6);
      const uint64_t local = uint64_t(w[14]) | (uint64_t(w[15]) << 32);
      const uint64_t remote = uint64_t(w[10]) | (uint64_t(w[11]) << 32);
      assert(w[12] > 0 && w[12] <= 576);
      std::memcpy(reinterpret_cast<void*>(local), reinterpret_cast<void*>(remote), w[12]);
      ring.cq[index * 16] = ((1u ^ ((ring.produced >> 14) & 1)) << 2) | (cq_error ? (1u << 24) : 0);
      ++ring.produced;
      ++posted_wqes;
    }
  }
}

template <class Function, size_t... I>
static void invoke(Function function, const GatherCall& args, std::index_sequence<I...>) {
  std::array<uint64_t, sizeof...(I)> words{};
  std::memcpy(words.data(), &args, sizeof(args));
  function(words[I]...);
}
template <class Function>
static void invoke(Function function, const GatherCall& args) {
  invoke(function, args, std::make_index_sequence<19>{});
}

static void check(unsigned lanes, unsigned value_bytes, int64_t count, int failure, bool legacy = false) {
  constexpr unsigned capacity = 4096, key_bytes = 1024, hot = capacity + 16;
  const uint64_t before_posts = posted_wqes;
  std::vector<Ring> rings(lanes);
  std::vector<Queue> queues(lanes);
  for (unsigned i = 0; i < lanes; ++i) {
    queues[i].sq = reinterpret_cast<uint64_t>(rings[i].sq.data());
    queues[i].cq = reinterpret_cast<uint64_t>(rings[i].cq.data());
    queues[i].sq_db = reinterpret_cast<uint64_t>(&rings[i].sq_db);
    queues[i].cq_db = reinterpret_cast<uint64_t>(&rings[i].cq_db);
    queues[i].sequence = rings[i].produced;
  }
  active_rings = &rings;
  AscendC::doorbell = execute_wqes;
  cq_error = failure == 3;
  std::vector<uint8_t> remote(capacity * (key_bytes + value_bytes));
  for (size_t i = 0; i < remote.size(); ++i) remote[i] = uint8_t((i * 17 + i / 256) % 251);
  std::vector<uint8_t> key(hot * key_bytes, 0xa5), value(hot * value_bytes, 0xa5);
  Region regions[] = {{reinterpret_cast<uint64_t>(key.data()), key.size()},
                      {reinterpret_cast<uint64_t>(value.data()), value.size()}};
  int32_t batch_error = 0, latch = failure == 2 ? -99 : 0;
  int32_t logical_error = failure == 4 ? -53 : 0;
  int64_t io[] = {0, 0}, logical_io[] = {count, 0}, wait = -777, counters[] = {0, 0};
  Params params{};
  params.queues = reinterpret_cast<uint64_t>(queues.data());
  params.regions = reinterpret_cast<uint64_t>(regions);
  params.count = reinterpret_cast<uint64_t>(io);
  params.error = reinterpret_cast<uint64_t>(&batch_error);
  params.latch = reinterpret_cast<uint64_t>(&latch);
  params.wait = reinterpret_cast<uint64_t>(&wait);
  params.remote = reinterpret_cast<uint64_t>(remote.data());
  params.remote_bytes = remote.size();
  params.capacity = capacity * 2;
  params.region_count = 2;
  params.lanes = lanes;
  params.read = 1;
  params.window = 16;
  std::vector<int64_t> slots(capacity), sources(capacity);
  for (unsigned i = 0; i < capacity; ++i) {
    slots[i] = i + 8;
    sources[i] = capacity - i - 1;
  }
  if (failure == 1) slots[0] = -1;
  std::vector<int16_t> source_ready(2 * 2096, 17), ready(source_ready.size(), -777);
  // Exceed the ready size and leave a partial final block. Success must skip
  // the table-only range; failure must sanitize every cell through its tail.
  std::vector<int32_t> table(source_ready.size() + 513, 127);
  GatherCall args{};
  args.params = reinterpret_cast<uint64_t>(&params);
  args.slots = reinterpret_cast<uint64_t>(slots.data());
  args.sources = reinterpret_cast<uint64_t>(sources.data());
  args.logical_io = reinterpret_cast<uint64_t>(logical_io);
  args.logical_error = reinterpret_cast<uint64_t>(&logical_error);
  args.ready_template = reinterpret_cast<uint64_t>(source_ready.data());
  args.ready = reinterpret_cast<uint64_t>(ready.data());
  args.physical_table = reinterpret_cast<uint64_t>(table.data());
  args.counters = reinterpret_cast<uint64_t>(counters);
  args.key_mr = 0;
  args.value_mr = 1;
  args.key_base = 0;
  args.value_base = capacity * key_bytes;
  args.key_bytes = key_bytes;
  args.value_bytes = value_bytes;
  args.logical_capacity = capacity;
  args.ready_words = ready.size();
  args.table_words = table.size();
  args.control = 2080;
  std::vector<int64_t> ids, offsets, lengths, remotes;
  if (legacy) {
    assert(!failure && count >= 0 && count <= capacity);
    for (int64_t i = 0; i < count; ++i) {
      ids.push_back(0);
      offsets.push_back(slots[i] * key_bytes);
      lengths.push_back(key_bytes);
      remotes.push_back(sources[i] * key_bytes);
      if (value_bytes) {
        ids.push_back(1);
        offsets.push_back(slots[i] * value_bytes);
        lengths.push_back(value_bytes);
        remotes.push_back(capacity * key_bytes + sources[i] * value_bytes);
      }
    }
    io[0] = ids.size();
    params.mr_ids = reinterpret_cast<uint64_t>(ids.data());
    params.offsets = reinterpret_cast<uint64_t>(offsets.data());
    params.lengths = reinterpret_cast<uint64_t>(lengths.data());
    params.remotes = reinterpret_cast<uint64_t>(remotes.data());
    ready = source_ready;
  }
  AscendC::block_count = lanes;
  for (unsigned i = 0; i < lanes; ++i) {
    AscendC::block_index = i;
    if (legacy)
      kvio_urma_transfer_v4(reinterpret_cast<GM_ADDR>(&params));
    else
      invoke(kvio_urma_gather_v1, args);
  }
  // The stream dependency retires every transfer block before the publisher.
  AscendC::block_count = 1;
  AscendC::block_index = 0;
  const uint64_t before_finish_blocks = AscendC::block_count_reads;
  if (legacy)
    kvio_urma_finish_v4(reinterpret_cast<GM_ADDR>(&params));
  else
    invoke(kvio_urma_finish_gather_v1, args);
  const bool failed = failure || count < 0 || count > capacity;
  if (!legacy) {
    const auto finish_words = failed ? table.size() : ready.size();
    assert(AscendC::block_count_reads - before_finish_blocks == (finish_words + 255) / 256);
  }
  if (!count || failure == 2 || failure == 4 || count < 0 || count > capacity) assert(posted_wqes == before_posts);
  assert((latch != 0) == failed && batch_error == latch);
  assert(wait == (failed ? -1 : count * (value_bytes ? 2 : 1)));
  if (legacy)
    assert(counters[0] == 0 && counters[1] == 0);
  else
    assert(counters[0] == 1 && counters[1] == (failed ? 0 : wait));
  if (failure == 2) assert(latch == -99);
  for (size_t i = 0; i < ready.size(); ++i) {
    const auto col = i % 2096;
    const int16_t expected = !failed ? 17 : (col == 2084 ? -1 : (col >= 32 && col < 2080 ? 0 : 17));
    assert(ready[i] == expected);
  }
  for (auto cell : table) assert(cell == (failed ? 0 : 127));
  if (!failed) {
    for (int64_t i = 0; i < count; ++i) {
      assert(std::memcmp(key.data() + slots[i] * key_bytes, remote.data() + sources[i] * key_bytes, key_bytes) == 0);
      if (value_bytes)
        assert(std::memcmp(value.data() + slots[i] * value_bytes,
                           remote.data() + capacity * key_bytes + sources[i] * value_bytes, value_bytes) == 0);
    }
    for (unsigned i = 0; i < 8 * key_bytes; ++i) {
      assert(key[i] == 0xa5 && key[key.size() - i - 1] == 0xa5);
    }
    for (unsigned i = 0; i < 8 * value_bytes; ++i) {
      assert(value[i] == 0xa5 && value[value.size() - i - 1] == 0xa5);
    }
  }
}
int main() {
  for (unsigned lanes : {1u, 2u, 64u})
    for (unsigned width : {0u, 128u}) {
      for (int count : {0, 1, 7, 65, 2047, 4096}) {
        check(lanes, width, count, 0);
        check(lanes, width, count, 0, true);
      }
      for (int failure = 1; failure <= 4; ++failure) check(lanes, width, 65, failure);
      check(lanes, width, -1, 0);
      check(lanes, width, 4097, 0);
    }
  assert(posted_wqes > 0);
  std::cout << "LOGICAL_GATHER_CPU_KERNEL_PASS\n";
}
