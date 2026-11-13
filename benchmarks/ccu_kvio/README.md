# Fixed CCU KV byte-transfer prototype

Stage 1 implementation for Ascend 950DT / CANN 9.2. This is an isolated
experiment, not a replacement for the production KVIO backend.

`main.cpp` uses the installed public HCOMM CCU APIs directly: two device-memory
ranks, one peer per rank, one UB_CTP channel, at most 16 immutable descriptors,
registered memory and exchanged memory tokens. It registers separate GET and
PUT kernels; there is no HCCL collective or alternate transport fallback.
Each byte transfer has its own completion event and EventWait. A device-memory
completion word is stored only after those waits. Host polling observes that
word before copying back and checking the complete destination, including guard
bytes, and the unmodified source. Payload generations change between launches.

## Build without NPU access

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCANN_ROOT="$ASCEND_HOME_PATH"
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/ccu_kvio --check-sdk
```

The contract test validates bounds, region layout, guards and changing byte
patterns on CPU. `--check-sdk` only verifies linked entry points. Neither
establishes working CCU hardware execution or correctness of a transfer.

## Run only on two reserved devices

Do not stop an existing service or allocate resources from its communication
domain. Use a separate container/process and two reserved ranks. Example with
physical devices 6 and 7 exposed as user ordinals 0 and 1:

```sh
export ASCEND_RT_VISIBLE_DEVICES=6,7
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
timeout 120s ./build/ccu_kvio --run-exclusive 0 1 4 4096 100 > round1.jsonl
timeout 120s ./build/ccu_kvio --run-exclusive 0 1 4 4096 100 > round2.jsonl
```

Check container device mapping before choosing ordinals. The prototype selects
the first UB_CTP endpoint and registers on die 0. An endpoint/die mismatch must
fail; it is not automatically repaired. Host memory/remote Host DRAM, multi-node
bootstrap, multiple outstanding batches, dynamic misses, cancellation and Graph
replay are not implemented. Error exits terminate the experiment; do not reuse
its resource handles after a timeout. Successful teardown destroys communication
domains before freeing their registered buffers.

Sweep descriptor counts 1/4/16 and payloads 1/127/4096/65536/1048576 bytes. Each
operation uses five warmups, then validates every measured iteration. Keep the
same registered region and descriptor count for the entire operation. No
allocation, registration, source initialization or byte validation is included
in the reported interval.

## Evidence and timing boundaries

The emitted scope is **host_launch_completion**: wall time from host kernel
launch through a synchronous completion-word read. It includes launch and host
polling overhead. It is not pure link latency, CCU-only device time, Attention
time, or full Decode time. Raw samples and P50/P95 are emitted only after byte
and guard checks pass. The current implementation serializes descriptor
operations with per-descriptor waits; it is an initial completion-semantics
probe, not a maximum-bandwidth implementation.

Before accepting a CCU execution claim, capture a profiler trace containing CCU
tasks corresponding to these kernels. A selected environment mode, linked CCU
symbols, or low whole-card utilization alone does not establish CCU execution.

Follow-on measurements require the following separately implemented stages:

1. Run and validate fixed GET/PUT on reserved hardware; retain the device and
   software versions, two rounds, raw samples and trace.
2. Add an explicit AIV/URMA baseline with identical bytes/layout/registration,
   plus device-side timing. Compare AIV active cycles or traced task duration;
   do not infer AIV occupancy from npu-smi percentages.
3. Add the actual Attention caller on a separate stream and compare serial
   transfer+Attention against overlapped execution, checking the output and
   enforcing the transfer-completion dependency before consuming each slot.
   This is an Attention overlap benchmark, not full Decode.
4. Add the model runner to measure actual Decode step time with matched BS,
   MTP, TopK, sequence length, hit rate, dtype and model configuration.
5. Only after those checks add bounded dynamic-miss descriptors and Graph
   capture/replay with fixed addresses and explicit epoch/slot lifetime.

## API references

- [CCU Read](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/commopdev/docs/en/api_ref/comm_opdev/data_plan_api/ccu/data_movement/Read.md)
- [Completion EventRecord semantics](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/commopdev/docs/en/api_ref/comm_opdev/data_plan_api/ccu/synchronization/EventRecord.md)
- Actual signatures must match the active CANN headers, including
  `include/hcomm/ccu/{ccu_launch.h,ccu_res.h,ccu_primitives.hpp}`.
