# ruff: noqa: I001, E402
# Import order installs experiment hooks before importing vLLM/NPU modules.
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
import a5_offload_compat  # noqa: F401 - installs import hooks
import torch
import torch_npu  # noqa: F401 - registers NPU support
import vllm_ascend

vllm_ascend.__path__.insert(0, "/workspace/mxfp4-offload/binding")
from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch.npu.set_device(0)


def dev(data):
    return torch.tensor(data, dtype=torch.int32, device="npu")


width = 4
slots = 16384
stride = slots + 3 * 128
index = torch.full((1, 81920), -1, dtype=torch.int32, device="npu")
reverse = torch.full((1, slots), -1, dtype=torch.int32, device="npu")
initial = (
    torch.arange(width, dtype=torch.int32, device="npu")[:, None, None] * 1024
    + torch.arange(2, dtype=torch.int32, device="npu")[None, :, None] * 8192
    + torch.arange(1024, dtype=torch.int32, device="npu")[None, None, :]
    + 4096
).flatten()
free = initial.reshape(1, -1).clone()
heads = torch.zeros((1, width * 2 * 16), dtype=torch.int32, device="npu")
topk = torch.arange(2048, dtype=torch.int32, device="npu").repeat(width, 1)
ids = dev([1])
lengths = dev([4096])
cumulative = dev([4])
bt = torch.arange(32, dtype=torch.int32, device="npu").reshape(1, -1)


def lookup():
    return torch.ops._C_ascend.dsa_lookup_prepare_plan(
        index, reverse, free, heads, topk, ids, lengths, cumulative, bt, 3, stride, False, False, True, 0
    )


def maintain(result):
    resident, membership, packed = result
    rows = width
    pools = packed[rows * 2048 : rows * 2048 + rows]
    modes = packed[rows * 2048 + rows * 5 : rows * 2048 + rows * 6]
    torch.ops._C_ascend.dsa_maintain(index, reverse, free, heads, pools, resident, modes, rows, 0, 3)


result = lookup()
maintain(result)
torch.npu.synchronize()
print("A5 Lookup + Maintain eager PASS", [(list(x.shape), str(x.dtype)) for x in result], flush=True)
assert (index[0, :2048] >= 0).all().item()
# Repeat hits, then capture a lookup-to-asynchronous-maintain dependency.
stream = torch.npu.Stream()
ready = torch.npu.Event()
done = torch.npu.Event()
result = lookup()
ready.record()
with torch.npu.stream(stream):
    stream.wait_event(ready)
    maintain(result)
    done.record()
torch.npu.current_stream().wait_event(done)
torch.npu.synchronize()
print("A5 asynchronous Maintain stream PASS", flush=True)
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    result = lookup()
    ready.record()
    with torch.npu.stream(stream):
        stream.wait_event(ready)
        maintain(result)
        done.record()
    torch.npu.current_stream().wait_event(done)
graph.replay()
torch.npu.synchronize()
assert (index[0, :2048] >= 0).all().item()
print("A5 Lookup + async Maintain NPUGraph replay PASS", flush=True)
Path("/workspace/lookup-maintain-a5/operator-result.json").write_text(
    json.dumps({"eager": "passed", "async_stream": "passed", "graph_replay": "passed"}, indent=2)
)
