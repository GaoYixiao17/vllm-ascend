// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "transport.hpp"
#include <functional>
#include <map>
#include <stdexcept>
#include <tuple>

namespace native_urma {
// Worker-scoped MR ownership. Logical windows remain distinct and bounded;
// aliases only share the physical registration and never expand access bounds.
class AllocationRegistry {
 public:
  using Key = std::tuple<unsigned, uint64_t, uint64_t>;
  using Query = std::function<Region(uint64_t)>;
  using Register = std::function<void*(const Region&)>;
  using Unregister = std::function<void(void*)>;
  AllocationRegistry(unsigned device, Query query, Register reg, Unregister unreg)
      : device_(device), query_(query), reg_(reg), unreg_(unreg) {}
  AllocationRegistry(const AllocationRegistry&) = delete;
  AllocationRegistry& operator=(const AllocationRegistry&) = delete;
  void acquire(const Region& logical) {
    if (!logical.address || !logical.bytes || logical.address > UINT64_MAX - logical.bytes)
      throw std::runtime_error("invalid logical MR window");
    const Region allocation = query_(logical.address);
    if (!allocation.address || !allocation.bytes || allocation.address > UINT64_MAX - allocation.bytes ||
        logical.address < allocation.address || logical.bytes > allocation.bytes ||
        logical.address - allocation.address > allocation.bytes - logical.bytes)
      throw std::runtime_error("logical MR spans mapped allocations; direct mode requires one allocation");
    Key key{device_, allocation.address, allocation.bytes};
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      // Reserve bookkeeping before obtaining an external resource.
      it = entries_.emplace(key, Entry{}).first;
      try {
        it->second.handle = reg_(allocation);
        if (!it->second.handle) throw std::runtime_error("null physical MR handle");
      } catch (...) {
        entries_.erase(it);
        throw;
      }
    }
    ++it->second.references;
    ++logical_count_;
  }
  // Called only after all QPs stop. Successful unregistrations are erased;
  // a failed one and its aliases remain owned and can be retried.
  void close() {
    while (!entries_.empty()) {
      auto it = entries_.begin();
      unreg_(it->second.handle);
      entries_.erase(it);
    }
    logical_count_ = 0;
  }
  size_t physical_count() const { return entries_.size(); }
  size_t logical_count() const { return logical_count_; }
  uint64_t registered_bytes() const {
    uint64_t bytes = 0;
    for (const auto& entry : entries_) bytes += std::get<2>(entry.first);
    return bytes;
  }
  size_t references(const Key& key) const { return entries_.at(key).references; }

 private:
  struct Entry {
    void* handle = nullptr;
    size_t references = 0;
  };
  unsigned device_;
  Query query_;
  Register reg_;
  Unregister unreg_;
  std::map<Key, Entry> entries_;
  size_t logical_count_ = 0;
};
}  // namespace native_urma
