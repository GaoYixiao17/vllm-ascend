# Native KVIO online P/D

KVIO uses the persistent A5 URMA backend only. The local-copy mock, mapped-Host
mock, snapshot mock connector and their Graph/multi-rank test modes were removed.
Legacy `kvio_mock` fields are rejected in both sparse-offload and connector
configuration; remove the field entirely rather than setting it to false.

Use `transfer_backend="kvio"`, `lookup_backend="turbo_lookup"` and provide
`kvio_urma_endpoint`, `kvio_urma_library` and `kvio_urma_kernel`. Current native
admission requires A5, TP1, eager execution, PP=PCP=DCP=1 and disabled prefetch.
MTP is either disabled or eager MTP3. The MemFabric backend remains separate.

Initial P/D ingress still uses bounded TCP frames. The consumer uploads frame
bytes through a bounded NPU staging buffer into remote Host DRAM with actual
URMA PUT and readback validation. Decode demand GET and confirmed full-page
writeback use registered KV tensors directly, without an explicit bounce mode.

See [backend details](../../csrc/kvio_urma/README.md) and
[reduced GLM MTP3 run](README_glm_mtp.md). The native model controller no longer
runs a local mock reference or claims token parity without an external reference.
Historical comparison results are not rewritten by this cleanup.
