# Minimal NPU single-sided Host-memory experiment

Status on the tested A5 environment (2026-11-12): resource initialization and
remote MR import succeed, but 576-byte NPU GET/PUT do not pass. GET returns
SendWait `0x3002`; PUT returns `0x0302`, and verified Host bytes remain unchanged.
Reciprocal RM import and a same-host PUT control also fail. This reproducer
must not be treated as a validated transport backend.

This standalone diagnostic uses the existing `nids_container_e2e` GetPutBatch
and SendWait kernels. It skips the DsaKvGather planner and the unavailable
`kv_hash_staged_server`. It does not change the vLLM integration.

`host_server.c` registers 32 MiB of Host memory through native URMA, exports its
actual segment and jetty metadata, and answers control commands. It never posts
a CPU READ/WRITE work request. `npu_client.py` registers a small NPU buffer and
submits GET (`0x46`) and PUT (`0x45`) from the NPU kernel. TCP carries commands
and verification replies only; no KV payload travels over TCP.

## Run

Requirements: two reachable A5 machines with a configured UB fabric, matching
URMA/CANN drivers, native URMA development headers on the Host server, and the
Python 3.12 NIDS bundle in the NPU container. The initial target is one 576-byte
IO. Do not increase the count until both operations pass.

On the remote Host, using the device name corresponding to its intended EID:

```bash
gcc -O2 -Wall -Wextra -Werror -I/usr/include/ub/umdk/urma host_server.c \
    -L/usr/lib64 -lurma -o host_server
./host_server udmac0d1e2 192.168.0.214 29761 endpoint.yaml
```

`bash csrc/kvio_urma/build_env.sh --with-server` from the repository root
compiles the same binary (honoring URMA_INC/URMA_LIB overrides) next to the
native artifacts.

For the UB-G (cross-switch, RTP) variant the server must be started with the
transport switch and the client's EID so it can publish its server-to-client
TP handle into the endpoint file. The EID is an IPv6-shaped container of an
IPv4-mapped address (the fabric routes IPv4 only): plain IPv4 text,
`::ffff:`-mapped IPv6 text and full IPv6 text are all accepted.

```bash
UMC_JETTY_TP=rtp UMC_PEER_EID=<client-eid> \
    ./host_server udmac0d1e2 192.168.0.214 29761 endpoint.yaml
```

Wait for `READY`. Copy the newly generated `endpoint.yaml` into the NPU
container while this server remains running. Registrations and jetty IDs are
valid only for that live process; regenerate and copy the file on every run.

Inside the NPU container:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /vllm-workspace/vllm-ascend/nids_container_e2e/env.sh
export ASCEND_CUSTOM_OPP_PATH=/vllm-workspace/vllm-ascend/nids_container_e2e/vendors/vllm-ascend_transformer
export UMC_URMA_DEVICE_NAME=udmac0d1e2
export UMC_JETTY_TP=ctp
timeout 100 python3 -u npu_client.py \
    --local-ip 192.168.0.60 --server-ip 192.168.0.214 \
    --endpoints endpoint.yaml --counts 1 --rounds 3 \
    --result npu-result.json > client.log 2>&1
```

UB-G clients must switch the transport-point type explicitly
(`export UMC_JETTY_TP=rtp` or `--jetty-tp rtp`) and use an endpoint file from
an RTP server. The profile stays `ubc` on both paths; nothing normalizes CTP
into RTP, and mismatched sides hang with empty CQs rather than erroring.

The server terminates after the client sends `QUIT`. It accepts one client.
Use `--operations PUT --rounds 1` to diagnose writes independently. The optional
`--reciprocal-import-log client.log` asks the server to import the first actual
NPU jetty logged by this same process. This is an experimental diagnostic for
RM reciprocity, uses this bundle's token value 4242, and depends on its log
format. The default test does not require log parsing.

After a passing 576-byte test, restart the Host server, copy fresh metadata,
then run `--counts 1 16 4096 --rounds 3`.

## Oracles and memory use

Success requires zero GetPutBatch and SendWait results, exact NPU payload bytes,
unchanged local guards, and exact remote bytes plus all guards across the
32 MiB registered Host segment. Payload patterns change by operation and round.
Remote block `j+1` starts at `(j+1)*4096`; each transfer is 576 bytes. The hash
table capacity is deliberately below four to select arithmetic addressing.

The largest NPU payload is 2.25 MiB plus 128 guard bytes. The PyTorch allocator
is capped at 256 MiB, **which does not cap the external NIDS runtime**. The
runtime separately allocates staging, flags, queue resources and diagnostics
(observed staging about 185 MiB and dump workspace 75 MiB). This is a small
operator experiment, not a model load, performance benchmark, or GLM Decode
validation. JSON records distinguish local payload matches from remote writes.

The YAML exporter follows the installed CANN `hccp_ctx.h` UB QpKey convention
(24-byte jetty ID and transport mode, padded to 32 bytes). MemKey bytes and size
come from `urma_get_seg_ctx`, not a guessed memory key. Verify ABI compatibility
before using a different driver. Endpoint files contain live memory metadata;
keep them within the experiment machines.
