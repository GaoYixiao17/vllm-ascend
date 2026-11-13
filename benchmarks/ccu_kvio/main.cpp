// Fixed, registered device-memory GET/PUT. No fallback transport.
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_res.h>
#include <hccl/hccl_ccu_res.h>
#include <hcomm/hcomm_res.h>
#include <hcomm/ccu/ccu_launch.h>
#include <hcomm/ccu/ccu_res.h>
#include <hcomm/ccu/ccu_primitives.hpp>
#include "contract.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>
#include <thread>
#include <vector>

using namespace ccu_kvio;
using Clock = std::chrono::steady_clock;
static void check(int code, const char* call) {
    if (code) throw std::runtime_error(std::string(call) + " failed: " + std::to_string(code));
}
#define CHECK(call) check(static_cast<int>(call), #call)
struct KernelConfig {
    ChannelHandle channel;
    uint64_t local, remote, local_token, remote_token, done;
    uint64_t bytes;
    uint32_t count;
    bool put;
};
static CcuResult emit(CcuKernelArg opaque) {
    using namespace AscendC::ccu;
    auto& c = *static_cast<KernelConfig*>(opaque);
    // Emitted at registration, with fixed addresses, tokens and descriptor count.
    for (uint32_t i = 0; i < c.count; ++i) {
        LocalAddr local;
        RemoteAddr remote;
        Variable length;
        Event complete;
        local.addr = c.local + offset(i, c.bytes);
        local.token = c.local_token;
        remote.addr = c.remote + offset(i, c.bytes);
        remote.token = c.remote_token;
        length = c.bytes;
        if (c.put) CHECK(Write(c.channel, remote, local, length, complete));
        else CHECK(Read(c.channel, local, remote, length, complete));
        CHECK(EventWait(complete));
    }
    // One launch at a time: host clears before launch and observes after all waits.
    Variable finished;
    finished = uint64_t{1};
    CHECK(Store(c.done, finished));
    return CCU_SUCCESS;
}
static EndpointDesc endpoint(int device) {
    int32_t logical = -1;
    CHECK(aclrtGetLogicDevIdByUserDevId(device, &logical));
    uint32_t count = 0;
    CHECK(HcommEndpointGetDescNum(logical, &count));
    std::vector<EndpointDesc> endpoints(count);
    CHECK(HcommEndpointGetDescs(logical, &count, endpoints.data()));
    for (auto e : endpoints) if (e.protocol == COMM_PROTOCOL_UB_CTP) return e;
    throw std::runtime_error("No UB_CTP endpoint; no alternate transport selected");
}
static void upload(void* dst, const std::vector<uint8_t>& data) {
    CHECK(aclrtMemcpy(dst, data.size(), data.data(), data.size(), ACL_MEMCPY_HOST_TO_DEVICE));
}
static void validate(void* device, const std::vector<uint8_t>& expected) {
    std::vector<uint8_t> actual(expected.size());
    CHECK(aclrtMemcpy(actual.data(), actual.size(), device, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST));
    if (actual != expected) throw std::runtime_error("Byte/guard mismatch; no timing result accepted");
}
int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--check-sdk") {
        bool ok = HcclCommInitAll && HcommCcuKernelRegisterStart && HcommCcuKernelRegister &&
            HcommCcuKernelRegisterEnd && HcommCcuKernelLaunch;
        std::cout << "CCU SDK symbols " << (ok ? "resolved" : "missing") << "; no device initialized\n";
        return ok ? 0 : 1;
    }
    if (argc != 7 || std::string(argv[1]) != "--run-exclusive") {
        std::cerr << "Usage: ccu_kvio --run-exclusive DEV0 DEV1 COUNT BYTES ITERATIONS\n"
                     "Requires two reserved devices. GET/PUT uses device memory, not Host DRAM.\n";
        return 2;
    }
    int32_t devices[]{std::stoi(argv[2]), std::stoi(argv[3])};
    auto rawCount = std::stoull(argv[4]);
    uint64_t bytes = std::stoull(argv[5]);
    auto rawIterations = std::stoull(argv[6]);
    if (rawCount > kCapacity || !rawIterations || rawIterations > 10000)
        throw std::invalid_argument("Descriptor capacity or iteration limit exceeded");
    uint32_t count = static_cast<uint32_t>(rawCount);
    uint32_t iterations = static_cast<uint32_t>(rawIterations);
    if (devices[0] < 0 || devices[1] < 0 || devices[0] == devices[1])
        throw std::invalid_argument("Invalid device pair or iterations");
    uint64_t size = region_size(count, bytes);
    if (!HcclCommInitAll || !HcommCcuKernelRegisterStart || !HcommCcuKernelRegister ||
        !HcommCcuKernelRegisterEnd || !HcommCcuKernelLaunch)
        throw std::runtime_error("Required CCU/HCCL entry point is unavailable");
    CHECK(aclInit(nullptr));
    HcclComm comm[2]{};
    CHECK(HcclCommInitAll(2, devices, comm));
    void* regions[2]{};
    EndpointDesc endpoints[2];
    HcclMemHandle memory[2]{};
    uint64_t token[2]{};
    for (int r = 0; r < 2; ++r) {
        CHECK(aclrtSetDevice(devices[r]));
        CHECK(aclrtMalloc(&regions[r], size, ACL_MEM_MALLOC_HUGE_FIRST));
        CommMem desc{COMM_MEM_TYPE_DEVICE, regions[r], size};
        CHECK(HcclCommMemReg(comm[r], "ccu_kvio_bytes", &desc, &memory[r]));
        CHECK(HcommCcuGetMemToken(reinterpret_cast<uint64_t>(regions[r]), size, &token[r]));
        endpoints[r] = endpoint(devices[r]);
    }
    ChannelHandle channels[2]{};
    std::exception_ptr errors[2];
    auto setup = [&](int r) {
        try {
            CHECK(aclrtSetDevice(devices[r]));
            HcclChannelDesc desc;
            CHECK(HcclChannelDescInit(&desc, 1));
            desc.remoteRank = 1-r;
            desc.channelProtocol = COMM_PROTOCOL_UB_CTP;
            desc.localEndpoint = endpoints[r];
            desc.remoteEndpoint = endpoints[1-r];
            desc.memHandles = &memory[r];
            desc.memHandleNum = 1;
            CHECK(HcclChannelAcquire(comm[r], COMM_ENGINE_CCU, &desc, 1, &channels[r]));
        } catch (...) { errors[r] = std::current_exception(); }
    };
    std::thread a(setup, 0), b(setup, 1);
    a.join(); b.join();
    for (auto e : errors) if (e) std::rethrow_exception(e);
    CHECK(aclrtSetDevice(devices[0]));
    CcuInsHandle instance[2]{};
    uint32_t num = 2;
    CHECK(HcclCommQueryCcuIns(comm[0], instance, &num));
    if (!num) throw std::runtime_error("No CCU instance; no fallback permitted");
    ThreadHandle thread;
    CHECK(HcclThreadAcquire(comm[0], COMM_ENGINE_CCU, 1, 1, &thread));
    void* done = nullptr;
    CHECK(aclrtMalloc(&done, 64, ACL_MEM_MALLOC_HUGE_FIRST));
    HcclMemHandle doneMemory;
    CommMem doneDesc{COMM_MEM_TYPE_DEVICE, done, 64};
    CHECK(HcclCommMemReg(comm[0], "ccu_kvio_completion", &doneDesc, &doneMemory));
    KernelConfig config{channels[0], reinterpret_cast<uint64_t>(regions[0]),
        reinterpret_cast<uint64_t>(regions[1]), token[0], token[1],
        reinterpret_cast<uint64_t>(done), bytes, count, false};
    for (bool put : {false, true}) {
        config.put = put;
        const void* args[]{&config};
        CcuKernelHandle kernel;
        CHECK(HcommCcuKernelRegisterStart(instance[0]));
        // Single endpoint and a single channel; die 0 is intentionally explicit.
        CHECK(HcommCcuKernelRegister(instance[0], 0, put ? "kv_put" : "kv_get",
            reinterpret_cast<const void*>(&emit), args, 1, &kernel));
        CHECK(HcommCcuKernelRegisterEnd(instance[0]));
        uint32_t taskArgs = 0;
        CHECK(HcommCcuGetTaskArgsNum(kernel, &taskArgs));
        if (taskArgs) throw std::runtime_error("Unexpected runtime argument count");
        std::vector<double> times;
        for (uint32_t generation = 0; generation < iterations + 5; ++generation) {
            std::vector<uint8_t> source(size, 0xA5), target(size, 0x5A), expected = target;
            for (uint32_t i = 0; i < count; ++i)
                for (uint64_t j = 0; j < bytes; ++j)
                    expected[offset(i,bytes)+j] = source[offset(i,bytes)+j] = pattern(j+i*bytes,generation);
            int src = put ? 0 : 1, dst = 1-src;
            CHECK(aclrtSetDevice(devices[src])); upload(regions[src],source);
            CHECK(aclrtSetDevice(devices[dst])); upload(regions[dst],target);
            CHECK(aclrtSetDevice(devices[0]));
            uint64_t flag = 0;
            CHECK(aclrtMemcpy(done,64,&flag,8,ACL_MEMCPY_HOST_TO_DEVICE));
            auto start = Clock::now();
            CHECK(HcommCcuKernelLaunch(thread,kernel,nullptr,0));
            while (!flag) {
                CHECK(aclrtMemcpy(&flag,8,done,8,ACL_MEMCPY_DEVICE_TO_HOST));
                if (Clock::now()-start > std::chrono::seconds(10))
                    throw std::runtime_error("CCU completion timeout; results rejected");
            }
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            CHECK(aclrtSetDevice(devices[dst])); validate(regions[dst],expected);
            CHECK(aclrtSetDevice(devices[src])); validate(regions[src],source);
            CHECK(aclrtSetDevice(devices[0]));
            if (generation >= 5) times.push_back(us);
        }
        std::sort(times.begin(),times.end());
        std::cout << "{\"backend\":\"ccu\",\"scope\":\"host_launch_completion\",\"op\":\""
                  << (put?"put":"get") << "\",\"descriptors\":" << count
                  << ",\"bytes_per_descriptor\":" << bytes << ",\"iterations\":" << iterations
                  << ",\"warmup\":5,\"p50_us\":" << times[times.size()/2]
                  << ",\"p95_us\":" << times[static_cast<size_t>(.95*(times.size()-1))]
                  << ",\"byte_guard_check\":true,\"samples_us\":[";
        for (size_t i=0;i<times.size();++i) std::cout << (i?",":"") << times[i];
        std::cout << "]}" << std::endl;
    }
    for (int r=0;r<2;++r) {
        CHECK(aclrtSetDevice(devices[r]));
        CHECK(HcclCommDestroy(comm[r])); CHECK(aclrtFree(regions[r]));
        if (r==0) CHECK(aclrtFree(done));
    }
    CHECK(aclFinalize());
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return 1;
}
