// SPDX-License-Identifier: Apache-2.0
// Explicit contexts avoid a process-global MR registry and coexist with UMC.
#include <ATen/ATen.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <dlfcn.h>
#include <cstdio>
#include <memory>
#include <mutex>
#include <vector>

#include "../../kvio_urma/transport.hpp"
#include "../../kvio_urma/gather.hpp"
#include "../../kvio_urma/fused.hpp"
#include "urma_context.h"

namespace {
using native_urma::Region;
using native_urma::GatherCall;
using Tensors = std::vector<at::Tensor>;

struct State {
  void* library = nullptr;
  void* handle = nullptr;
  Tensors regions, workspace;
  int64_t device = -1;
  bool ready = false, failed = false, closing = false, fused = false;
  /* Two-phase wire bootstrap: created but not yet attached (no import). */
  bool wire = false, attached = false;
  int64_t required_bytes = 0;
  unsigned abi = 0;
  std::mutex mutex;
  ~State() { if (library) dlclose(library); }

  template <typename F> F symbol(const char* name) const {
    auto value = dlsym(library, name);
    TORCH_CHECK(value, "UBC library missing symbol ", name);
    return reinterpret_cast<F>(value);
  }
  template <typename F, typename... Args>
  void call(const char* name, Args... args) {
    char error[2048] = {};
    int rc = symbol<F>(name)(args..., error, sizeof(error));
    TORCH_CHECK(rc == 0, "UBC ", name, ": ", error);
  }
};

using Create = int (*)(unsigned, const char*, const char*, const char*, unsigned, unsigned,
                       const Region*, unsigned, void**, char*, size_t);
using CreateWire = int (*)(unsigned, const char*, int, unsigned, unsigned,
                           const Region*, unsigned, void**, char*, size_t);
using AttachWire = int (*)(void*, const char*, const char*, char*, size_t);
using Bind = int (*)(void*, const uint64_t*, unsigned, char*, size_t);
using Submit = int (*)(void*, void*, unsigned, char*, size_t);
using Gather = int (*)(void*, void*, const GatherCall*, char*, size_t);
using Control = int (*)(void*, char*, size_t);

class Context : public torch::CustomClassHolder {
 public:
  explicit Context(const std::string& library) : state_(std::make_unique<State>()) {
    state_->library = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(state_->library, "Cannot load UBC native library: ", dlerror());
    state_->abi = state_->symbol<unsigned (*)()>("kvio_urma_abi_version")();
    TORCH_CHECK(state_->abi == 4 || state_->abi == 5,
                "UBC requires paired native library and kernel ABI4/5");
  }
  ~Context() override {
    // Never tear down ACL or free MR-backed tensors from a GC/destructor thread.
    // If explicit close failed/was omitted, retain the entire resource owner.
    if (state_->handle) {
      std::fprintf(stderr, "UBC: unclosed context quarantined; registrations retained until worker exit\n");
      (void)state_.release();
    }
  }

  void initialize(Tensors regions, Tensors workspace, const std::string& endpoint_device,
                  const std::string& endpoint, const std::string& kernel, int64_t lanes,
                  int64_t window, int64_t capacity, int64_t required_bytes, bool fused) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(!s.handle && !s.failed && !s.closing, "UBC context initialization is immutable");
    TORCH_CHECK(!regions.empty() && workspace.size() == 8, "UBC requires regions and eight workspace tensors");
    TORCH_CHECK(capacity > 0 && capacity <= 131072 && !(capacity & (capacity - 1)), "Invalid UBC capacity");
    TORCH_CHECK(lanes > 0 && lanes <= 64 && window > 0 && window <= 64 && required_bytes > 0,
                "Invalid UBC transport geometry");
    s.device = regions[0].device().index();
    for (const auto& t : regions) check_tensor(t, at::kByte, 1);
    const at::ScalarType types[] = {at::kLong, at::kLong, at::kLong, at::kLong,
                                    at::kLong, at::kInt, at::kLong, at::kInt};
    const int64_t sizes[] = {2, capacity, capacity, capacity, capacity, 1, 1, 1};
    for (size_t i = 0; i < workspace.size(); ++i) check_tensor(workspace[i], types[i], sizes[i]);
    int32_t current = -1;
    TORCH_CHECK(aclrtGetDevice(&current) == ACL_SUCCESS && current == s.device, "UBC current device mismatch");
    s.regions = std::move(regions);
    s.workspace = std::move(workspace);
    std::vector<Region> native_regions;
    std::vector<uint64_t> pointers;
    for (const auto& t : s.regions) native_regions.push_back({uint64_t(t.data_ptr()), uint64_t(t.nbytes())});
    for (const auto& t : s.workspace) pointers.push_back(uint64_t(t.data_ptr()));
    try {
      s.call<Create>("kvio_urma_create", unsigned(s.device), endpoint_device.c_str(), endpoint.c_str(), kernel.c_str(),
                     unsigned(lanes), unsigned(window), native_regions.data(), unsigned(native_regions.size()), &s.handle);
      TORCH_CHECK(remote_bytes() >= required_bytes, "UBC remote segment smaller than configured layout");
      s.call<Bind>("kvio_urma_bind", s.handle, pointers.data(), unsigned(capacity));
      if (fused) { s.call<Control>("kvio_urma_enable_gather", s.handle);
        s.call<Control>("kvio_urma_enable_fused", s.handle); }
      s.fused = fused;
      s.ready = true;
    } catch (...) { s.failed = true; throw; }
  }

  /* UB-G wire bootstrap, phase 1: local device/RA context, jetty + QPs and
   * region registration only. The server's TP lookup toward this client
   * succeeds only after this returns, so the OOB descriptor exchange must
   * run between this and attach_wire. requested_transport: 0 RTP, 1 CTP,
   * anything else defers to UMC_JETTY_TP inside the native library. */
  void initialize_wire(Tensors regions, Tensors workspace, const std::string& endpoint_device,
                       int64_t lanes, int64_t window, int64_t capacity, int64_t required_bytes,
                       bool fused, int64_t requested_transport) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(!s.handle && !s.failed && !s.closing, "UBC context initialization is immutable");
    TORCH_CHECK(!regions.empty() && workspace.size() == 8, "UBC requires regions and eight workspace tensors");
    TORCH_CHECK(capacity > 0 && capacity <= 131072 && !(capacity & (capacity - 1)), "Invalid UBC capacity");
    TORCH_CHECK(lanes > 0 && lanes <= 64 && window > 0 && window <= 64 && required_bytes > 0,
                "Invalid UBC transport geometry");
    s.device = regions[0].device().index();
    for (const auto& t : regions) check_tensor(t, at::kByte, 1);
    const at::ScalarType types[] = {at::kLong, at::kLong, at::kLong, at::kLong,
                                    at::kLong, at::kInt, at::kLong, at::kInt};
    const int64_t sizes[] = {2, capacity, capacity, capacity, capacity, 1, 1, 1};
    for (size_t i = 0; i < workspace.size(); ++i) check_tensor(workspace[i], types[i], sizes[i]);
    int32_t current = -1;
    TORCH_CHECK(aclrtGetDevice(&current) == ACL_SUCCESS && current == s.device, "UBC current device mismatch");
    s.regions = std::move(regions);
    s.workspace = std::move(workspace);
    std::vector<Region> native_regions;
    std::vector<uint64_t> pointers;
    for (const auto& t : s.regions) native_regions.push_back({uint64_t(t.data_ptr()), uint64_t(t.nbytes())});
    for (const auto& t : s.workspace) pointers.push_back(uint64_t(t.data_ptr()));
    try {
      s.call<CreateWire>("kvio_urma_create_wire", unsigned(s.device), endpoint_device.c_str(),
                         int(requested_transport), unsigned(lanes), unsigned(window),
                         native_regions.data(), unsigned(native_regions.size()), &s.handle);
      s.call<Bind>("kvio_urma_bind", s.handle, pointers.data(), unsigned(capacity));
      s.wire = true;
      s.fused = fused;
      s.required_bytes = required_bytes;
    } catch (...) { s.failed = true; throw; }
  }

  /* UB-G wire bootstrap, phase 2: the server's DESC answer line plus the
   * kernel path complete the context (import, metadata, kernel, and the
   * deferred remote-size check and fused enable). */
  void attach_wire(const std::string& desc_line, const std::string& kernel) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(s.handle && s.wire && !s.attached && !s.failed && !s.closing,
                "UBC wire attach requires an unattached wire context");
    try {
      s.call<AttachWire>("kvio_urma_attach_wire", s.handle, desc_line.c_str(), kernel.c_str());
      s.attached = true;
      TORCH_CHECK(remote_bytes() >= s.required_bytes, "UBC remote segment smaller than configured layout");
      if (s.fused) { s.call<Control>("kvio_urma_enable_gather", s.handle);
        s.call<Control>("kvio_urma_enable_fused", s.handle); }
      s.ready = true;
    } catch (...) { s.failed = true; throw; }
  }

  bool is_ready() const { return state_->ready && !state_->closing && !state_->failed; }
  int64_t remote_bytes() const {
    TORCH_CHECK(state_->handle, "UBC context not initialized");
    return state_->symbol<uint64_t (*)(void*)>("kvio_urma_remote_bytes")(state_->handle);
  }
  std::string local_eid() const {
    TORCH_CHECK(state_->handle, "UBC context not initialized");
    char text[40] = {};
    TORCH_CHECK(state_->symbol<int (*)(void*, char*, size_t)>("kvio_urma_local_eid")
                    (state_->handle, text, sizeof(text)) == 0,
                "UBC local EID unavailable (queues not created)");
    return std::string(text);
  }
  std::vector<int64_t> stats() const {
    TORCH_CHECK(is_ready(), "UBC context unavailable");
    uint64_t values[6] = {};
    TORCH_CHECK(state_->symbol<int (*)(void*, uint64_t*, unsigned)>("kvio_urma_stats")
                    (state_->handle, values, 6) == 0, "UBC stats failed");
    return std::vector<int64_t>(values, values + 6);
  }
  void close() {
    auto& s = *state_;
    // Flush torch_npu's host task queue before the C API's device/QP drain.
    // Do not hold s.mutex here: queued handlers also take it.
    if (!s.handle) return;
    int32_t current = -1;
    TORCH_CHECK(aclrtGetDevice(&current) == ACL_SUCCESS && current == s.device, "UBC close device mismatch");
    c10_npu::device_synchronize();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.closing = true;
    if (s.handle) s.call<Control>("kvio_urma_close", s.handle);
    s.handle = nullptr;
    s.ready = false;
    s.regions.clear();
    s.workspace.clear();
  }

  void validate(const Tensors& regions, const Tensors& workspace) const {
    TORCH_CHECK(is_ready(), "UBC context unavailable or poisoned");
    TORCH_CHECK(regions.size() == state_->regions.size() && workspace.size() == state_->workspace.size(),
                "UBC registration/workspace changed");
    for (size_t i = 0; i < regions.size(); ++i) same_tensor(regions[i], state_->regions[i]);
    for (size_t i = 0; i < workspace.size(); ++i) same_tensor(workspace[i], state_->workspace[i]);
  }
  void launch(void* stream, unsigned read) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(is_ready(), "UBC context unavailable or poisoned");
    try { s.call<Submit>("kvio_urma_submit", s.handle, stream, read); }
    catch (...) { s.failed = true; throw; }
  }
  void gather(void* stream, const GatherCall& args) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(is_ready() && s.fused, "UBC fused Gather is not initialized");
    try { s.call<Gather>("kvio_urma_gather", s.handle, stream, &args); }
    catch (...) { s.failed = true; throw; }
  }
  void fused(void* stream, const native_urma::FusedCall& args) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(is_ready() && s.fused, "Fused Gather unavailable");
    using F = int (*)(void*, void*, const native_urma::FusedCall*, char*, size_t);
    try { s.call<F>("kvio_urma_fused", s.handle, stream, &args); }
    catch (...) { s.failed = true; throw; }
  }
  void configure_fused(int64_t interval, int64_t inflight) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.mutex);
    TORCH_CHECK(is_ready() && s.fused && s.abi == 5 && interval > 0 && inflight > 0 &&
                interval <= UINT32_MAX && inflight <= UINT32_MAX, "Invalid async Gather configuration");
    using F = int (*)(void*, unsigned, unsigned, char*, size_t);
    s.call<F>("kvio_urma_configure_fused", s.handle, unsigned(interval), unsigned(inflight));
  }
  std::vector<int64_t> queue_stats() const {
    TORCH_CHECK(state_->abi == 5 && state_->handle, "Queue statistics require ABI5");
    uint64_t values[512] = {};
    TORCH_CHECK(state_->symbol<int (*)(void*, uint64_t*, unsigned)>("kvio_urma_queue_stats")
      (state_->handle, values, 512) == 0, "Cannot read queue statistics");
    const auto lanes = stats().at(5);
    return std::vector<int64_t>(values, values + lanes * 8);
  }
  void check_tensor(const at::Tensor& t, at::ScalarType type, int64_t min_size) const {
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1 && t.device().index() == state_->device &&
                t.is_contiguous() && t.scalar_type() == type && t.numel() >= min_size,
                "UBC tensor device/dtype/size mismatch");
  }
 private:
  static void same_tensor(const at::Tensor& actual, const at::Tensor& bound) {
    TORCH_CHECK(actual.device() == bound.device() && actual.scalar_type() == bound.scalar_type() &&
                actual.is_contiguous() && actual.numel() == bound.numel() && actual.data_ptr() == bound.data_ptr(),
                "UBC requires the originally registered tensor storage");
  }
  std::unique_ptr<State> state_;
};

at::Tensor get_put_batch(const c10::intrusive_ptr<Context>& ctx, Tensors regions, Tensors workspace, int64_t opcode) {
  ctx->validate(regions, workspace);
  TORCH_CHECK(opcode == 0x45 || opcode == 0x46, "UBC expects PUT 0x45 or GET 0x46");
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("kvio_ubc_get_put_batch");
  // Persistent registrations belong to ctx. Do not retain tensor arguments in
  // the host task: destroying their last reference on the task-queue thread can
  // take the caching allocator lock while its caller is waiting for that queue.
  cmd.SetCustomHandler([ctx, stream, opcode]() -> int {
    ctx->launch(stream, unsigned(opcode == 0x46));
    return 0;
  });
  cmd.Run();
  return workspace[5];
}

at::Tensor send_wait(const c10::intrusive_ptr<Context>& ctx, Tensors regions, Tensors workspace) {
  ctx->validate(regions, workspace);
  // The native transfer kernel already drains CQ. Device checks retain the
  // same contract without a duplicate CQ poller or CPU .item() in Graph.
  auto expected = workspace[0].slice(0, 0, 1);
  auto error = workspace[5];
  error.copy_(at::where(error != 0, error,
                       at::where(workspace[6] == expected, at::zeros_like(error), at::full_like(error, -55))));
  workspace[7].copy_(at::where(workspace[7] != 0, workspace[7], error));
  return error;
}

void gather(const c10::intrusive_ptr<Context>& ctx, Tensors regions, Tensors workspace,
            Tensors tensors, std::vector<int64_t> geometry) {
  ctx->validate(regions, workspace);
  TORCH_CHECK(tensors.size() == 8 && geometry.size() == 7, "Invalid UBC Gather arguments");
  const at::ScalarType types[] = {at::kLong, at::kLong, at::kLong, at::kInt,
                                  at::kShort, at::kShort, at::kInt, at::kLong};
  for (size_t i = 0; i < tensors.size(); ++i) ctx->check_tensor(tensors[i], types[i], 1);
  TORCH_CHECK(tensors[0].numel() == tensors[1].numel() && tensors[2].numel() >= 2 && tensors[7].numel() == 2,
              "Invalid UBC Gather geometry");
  for (auto value : geometry) TORCH_CHECK(value >= 0, "Negative UBC Gather geometry");
  GatherCall args{0, uint64_t(tensors[0].data_ptr()), uint64_t(tensors[1].data_ptr()), uint64_t(tensors[2].data_ptr()),
                  uint64_t(tensors[3].data_ptr()), uint64_t(tensors[4].data_ptr()), uint64_t(tensors[5].data_ptr()),
                  uint64_t(tensors[6].data_ptr()), uint64_t(tensors[7].data_ptr()),
                  uint64_t(geometry[0]), uint64_t(geometry[1]), uint64_t(geometry[2]), uint64_t(geometry[3]),
                  uint64_t(geometry[4]), uint64_t(geometry[5]), uint64_t(tensors[0].numel()),
                  uint64_t(tensors[5].numel()), uint64_t(tensors[6].numel()), uint64_t(geometry[6])};
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("kvio_ubc_gather");
  cmd.SetCustomHandler([ctx, args, stream]() -> int {
    ctx->gather(stream, args);
    return 0;
  });
  cmd.Run();
}

at::Tensor fused_gather(const c10::intrusive_ptr<Context>& ctx, Tensors regions, Tensors workspace,
                        Tensors tensors, std::vector<int64_t> geometry) {
  ctx->validate(regions, workspace);
  TORCH_CHECK(tensors.size() == 5 && geometry.size() == 9, "Invalid fused Gather arguments");
  for (auto value : geometry) TORCH_CHECK(value >= 0, "Negative fused Gather geometry");
  auto query = tensors[0], prefix = tensors[1], table = tensors[2], member = tensors[3], ready = tensors[4];
  ctx->check_tensor(query, at::kInt, 2048);
  ctx->check_tensor(prefix, at::kInt, 1);
  ctx->check_tensor(table, at::kInt, 1);
  ctx->check_tensor(member, at::kShort, 1);
  ctx->check_tensor(ready, at::kShort, 1);
  TORCH_CHECK(query.dim() == 2 && query.size(1) == 2048 && prefix.numel() == query.size(0) &&
    table.dim() == 2 && table.size(0) == query.size(0) && member.size(0) == query.size(0) &&
    member.size(-1) == geometry[6] + 16 && member.numel() == query.size(0) * (geometry[6] + 16) &&
    ready.sizes() == member.sizes() && !ready.is_alias_of(member), "Invalid fused Gather shapes");
  TORCH_CHECK(geometry[7] < int64_t(regions.size()) && (!geometry[5] || geometry[8] < int64_t(regions.size())) &&
    geometry[4] > 0, "Invalid fused Gather MR");
  auto key = regions[geometry[7]], value = regions[geometry[5] ? geometry[8] : geometry[7]];
  TORCH_CHECK(key.numel() % geometry[4] == 0 && (!geometry[5] ||
    (value.numel() % geometry[5] == 0 && value.numel() / geometry[5] == key.numel() / geometry[4] &&
    geometry[7] != geometry[8])), "Fused Gather K/V geometry mismatch");
  native_urma::FusedCall args{0, uint64_t(query.data_ptr()), uint64_t(prefix.data_ptr()), uint64_t(table.data_ptr()),
    uint64_t(member.data_ptr()), uint64_t(key.data_ptr()), uint64_t(value.data_ptr()), uint64_t(ready.data_ptr()),
    uint64_t(geometry[0]), uint64_t(geometry[1]), uint64_t(geometry[2]), uint64_t(geometry[3]),
    uint64_t(geometry[4]), uint64_t(geometry[5]), uint64_t(key.numel() / geometry[4]), uint64_t(query.size(0)),
    uint64_t(table.size(1)), uint64_t(geometry[6]), uint64_t(geometry[7]), uint64_t(geometry[8])};
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("dsa_kv_gather_urma");
  cmd.SetCustomHandler([ctx, args, stream]() -> int {
    ctx->fused(stream, args);
    return 0;
  });
  cmd.Run();
  return ready;
}

int64_t physical_device_id(int64_t logical) {
  TORCH_CHECK(logical >= 0 && logical <= INT32_MAX, "Invalid logical NPU ID");
  int32_t physical = -1;
  TORCH_CHECK(aclrtGetPhyDevIdByLogicDevId(int32_t(logical), &physical) == ACL_SUCCESS && physical >= 0,
              "Cannot resolve physical NPU ID");
  return physical;
}
}  // namespace

static void register_transport(torch::Library& m) {
  m.class_<Context>("Context")
    .def(torch::init<std::string>())
    .def("initialize", &Context::initialize)
    .def("initialize_wire", &Context::initialize_wire)
    .def("attach_wire", &Context::attach_wire)
    .def("local_eid", &Context::local_eid)
    .def("is_ready", &Context::is_ready)
    .def("remote_bytes", &Context::remote_bytes)
    .def("stats", &Context::stats)
    .def("configure_fused", &Context::configure_fused)
    .def("queue_stats", &Context::queue_stats)
    .def("close", &Context::close);
  m.def("npu_get_put_batch(__torch__.torch.classes.kvio_ubc.Context context, Tensor(a!)[] regions, "
        "Tensor(b!)[] workspace, int opcode) -> Tensor(b!)");
  m.def("npu_send_wait(__torch__.torch.classes.kvio_ubc.Context context, Tensor[] regions, "
        "Tensor(a!)[] workspace) -> Tensor(a!)");
  m.def("npu_gather(__torch__.torch.classes.kvio_ubc.Context context, Tensor(a!)[] regions, "
        "Tensor(b!)[] workspace, Tensor(c!)[] tensors, int[] geometry) -> ()");
  m.def("dsa_kv_gather(__torch__.torch.classes.kvio_ubc.Context context, Tensor(a!)[] regions, "
        "Tensor(b!)[] workspace, Tensor(c!)[] tensors, int[] geometry) -> Tensor(c!)");
  m.def("physical_device_id(int logical) -> int", &physical_device_id);
}
static void register_transport_impl(torch::Library& m) {
  m.impl("npu_get_put_batch", &get_put_batch);
  m.impl("npu_send_wait", &send_wait);
  m.impl("npu_gather", &gather);
  m.impl("dsa_kv_gather", &fused_gather);
}

void register_urma_gather(torch::Library& ops) {
  // Register the custom class before parsing schemas that name it. Keeping
  // these Library owners alive also retains their registrations until exit.
  static torch::Library transport(torch::Library::DEF, "kvio_ubc", c10::nullopt, __FILE__, __LINE__);
  static torch::Library implementation(torch::Library::IMPL, "kvio_ubc",
                                       c10::DispatchKey::PrivateUse1, __FILE__, __LINE__);
  register_transport(transport);
  register_transport_impl(implementation);
  ops.def("dsa_kv_gather.urma(__torch__.torch.classes.kvio_ubc.Context context, Tensor(a!)[] regions, "
          "Tensor(b!)[] workspace, Tensor(c!)[] tensors, int[] geometry) -> Tensor(c!)");
  ops.impl("dsa_kv_gather.urma", c10::DispatchKey::PrivateUse1, &fused_gather);
  ops.impl("dsa_kv_gather.urma", c10::DispatchKey::Meta,
    [](const c10::intrusive_ptr<Context>&, Tensors, Tensors, Tensors tensors,
       std::vector<int64_t>) { return tensors.at(4); });
}
