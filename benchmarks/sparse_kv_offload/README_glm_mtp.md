# Reduced GLM W4A8 MTP3 validation on A5

This experiment uses the first ten main layers of the original GLM-5.2 W4A8
INT checkpoint and its actual draft layer. It is not a full 78-layer model
validation. The draft layer is remapped from source layer 78 to layer 10;
tensor contents and quantization metadata are retained. Do not substitute a
similarly named reduced checkpoint from a different model.

## Prepare weights

```bash
python benchmarks/sparse_kv_offload/prepare_reduced_checkpoint.py --help
```

The preparation tool writes provenance and a complete weight index. The MTP
variant hardlinks the ten-layer base shards and copies the remapped draft
weights. Source files are not modified. Only model configuration and tokenizer
files from an explicit allowlist accompany the weights.

## Runtime requirements

- Two dedicated Ascend950DT cards, one TP1 prefill engine and one TP1 decode
  engine. Both engines and their MTP draft execution run eagerly.
- Matching CANN, custom operators and native URMA ABI3 host/kernel artifacts.
- Working `npu-smi` inside the container. The installed Triton backend uses it
  to choose the A5 compiler path; merely mounting NPU devices is insufficient.
- Explicit device visibility and non-expandable PyTorch allocator segments.
  The controller writes each engine's device and HCCL port configuration.
- A live, dedicated remote Host DRAM registration, with endpoint metadata
  covering the complete KV layout. Keep the exporter alive until all decode
  contexts have closed. Endpoint files contain live access information and
  should remain private.

The A5 legacy W4A8 INT compatibility path expands one packed projection at a
time on NPU and uses signed INT8 GMM. This adds transient HBM and compute cost;
these results must not be presented as native packed-INT4 performance. There
is no CPU weight-unpack execution in the NPU branch and no KV bounce mode.

## Run

Inside the prepared container:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1
python benchmarks/sparse_kv_offload/run_native_glm_mtp.py \
  --model /models/GLM-5.2-w4a8-10layer-mtp \
  --output /experiment/glm-mtp-validation \
  --endpoint /experiment/model-endpoint.yaml \
  --library /experiment/urma-hccl/libkvio_urma.so \
  --kernel /experiment/urma-hccl/kernel.o
```

Choose an unused output directory. Defaults are 2303 prompt tokens, 12 output
tokens, batch size one, TopK 2048, MTP3 and two rounds per transport variant.
The prompt ends one token before a 128-token page boundary, allowing short
output to exercise confirmed full-page writeback. The controller runs native
URMA only; the former local-copy reference backend has been removed. It stops
only the process groups it creates.

Initial prefill-to-decode ingress uses the existing bounded TCP P/D connector.
The native variant tests NPU demand Gather and accepted-page writes against
remote Host DRAM; it does not establish an NPU-only prefill transport.

## Required evidence

Successful startup alone is insufficient. A passing native `summary.json` requires
nonzero actual draft proposals,
P/D byte hashes to agree, nonzero Gather descriptors and accepted full-page
writeback bytes, and completed request resources to return idle. Actual draft
acceptance is recorded independently and may be low for a reduced model.

Keep role logs, request JSON, sampling observations and metrics with the result.
The separate `native_mtp_contract.py` hardware test covers four-row descriptors,
zero/partial/full IO counts and speculative write guards. Its success does not
replace the model-level evidence above.
