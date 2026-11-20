"""Check early SFA consumption across disjoint request tiles on one NPU."""
import json
import os
import statistics
import sys
import types
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parent
DEVICE = "npu:0"
BS, WIDTH, HEADS, TOPK = 16, 4, 64, 2048
RANK = int(os.environ["GATHER_RANK"])
HOST = ("node04", "node03", "node05", "node07")[RANK // 2]
OFFSET = (RANK % 2) * (192 << 20)
POOL_BYTES = 512 << 20
PAGE, PAGE_COUNT, ROW_BYTES = 128, 512, 656
STRIDE, CONTROL, LANES = 16384, TOPK + 32, 8
ROUNDS, REPLAYS = 24, 4
CAPTURE = Path("/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118/results/glm53-dp16-snapshot/capture")
BASE = Path("/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118/results/full-6341a4689-node02/source")
NATIVE = Path("/home/bob/kvio-sfa-compare-1TcBxw/native")

torch.npu.set_device(0)
torch.set_num_threads(3)
for package, directory in (
    ("vllm_ascend", Path("/home/bob/kvio-sfa-urma-pipeline-20261119/source/vllm_ascend")),
    ("vllm_ascend.ops", Path("/home/bob/kvio-sfa-urma-pipeline-20261119/source/vllm_ascend/ops")),
    ("vllm_ascend.vllm_ascend_C", ROOT),
):
    module = types.ModuleType(package)
    module.__path__ = [str(directory)]
    sys.modules[package] = module
torch.ops.load_library(str(next((BASE / "vllm_ascend").glob("vllm_ascend_C*.so"))))
from vllm_ascend.ops.urma_gather import RemotePlane, UrmaGatherPool
def at_device(tensor):
    return tensor.to(DEVICE)


def read_payloads():
    rng = torch.Generator().manual_seed(11202026)
    raw = torch.randint(0, 256, (4 * PAGE_COUNT * PAGE, ROW_BYTES), generator=rng, dtype=torch.uint8)
    return raw, []


def create_workload(raw, misses):
    rows = BS * WIDTH
    rng = torch.Generator().manual_seed(20261119)
    topk = torch.stack([torch.randperm(PAGE_COUNT * PAGE - WIDTH, generator=rng)[:TOPK] for _ in range(rows)]).int()
    blocks = torch.stack([
        torch.randperm(PAGE_COUNT, generator=rng) + PAGE_COUNT * (req % 4) for req in range(BS)
    ]).repeat_interleave(WIDTH, dim=0).int()
    source_rows = blocks.gather(1, topk.long() // PAGE).long() * PAGE + topk.long() % PAGE
    hitmask = torch.ones((rows, TOPK), dtype=torch.bool)
    for row in range(rows):
        row_misses = 102 + int(row < 26)
        hitmask[row, torch.randperm(TOPK, generator=rng)[:row_misses]] = False
    rank = torch.arange(rows)
    local_slot = torch.arange(TOPK)[None, :] + (rank[:, None] % WIDTH) * TOPK
    dest_rows = (rank[:, None] // WIDTH) * STRIDE + local_slot
    cache = torch.zeros((BS * STRIDE, ROW_BYTES), dtype=torch.uint8)
    cache[dest_rows[hitmask]] = raw[source_rows[hitmask]]
    membership = torch.zeros((rows, 1, CONTROL + 16), dtype=torch.int16)
    membership[:, 0, CONTROL + 4] = (rank // WIDTH).short()
    membership[:, 0, CONTROL + 6] = STRIDE
    membership[:, 0, CONTROL - TOPK:CONTROL] = torch.where(hitmask, local_slot + 1, -local_slot - 1).short()
    expected_ready = membership.clone()
    expected_ready[:, 0, CONTROL - TOPK:CONTROL].abs_()
    expected_ready[:, 0, CONTROL + 7] = 0x5A52
    query = (torch.randn((rows, HEADS, 576), generator=rng) * .1).bfloat16()
    pool_table = torch.arange(BS * STRIDE // PAGE, dtype=torch.int32).reshape(BS, STRIDE // PAGE)
    hot = at_device(cache).view(torch.float8_e4m3fn).reshape(-1, PAGE, 1, ROW_BYTES)
    return (at_device(topk), at_device(membership), at_device(blocks), at_device(query), at_device(pool_table),
            hot, expected_ready, dest_rows[~hitmask], raw[source_rows[~hitmask]])


def upload(pool, raw, staging):
    dest = at_device(raw.flatten())
    chunk = staging.numel()
    for start in range(0, dest.numel(), chunk):
        count = min(dest.numel() - start, chunk)
        workspace = pool.workspace
        with pool.transaction():
            staging[:count].copy_(dest[start:start + count])
            workspace[0][0].fill_(1)
            workspace[0][1].zero_()
            workspace[1][0].fill_(1)
            workspace[2][0].zero_()
            workspace[3][0].fill_(count)
            workspace[4][0].fill_(OFFSET + start)
            workspace[5].zero_()
            pool.transfer(0x45)
        pool.check()


def stats(pool):
    pool.check()
    words = pool.context.queue_stats()
    for i in range(0,len(words),8):
        assert words[i+1] == words[i+4] == 0, words[i:i+8]
        assert words[i] == words[i+3], words[i:i+8]
    return words


def delta(a,b,index):
    return sum((y-x) % (1<<32) for x,y in zip(a[index::8],b[index::8]))


def barrier(name):
    d=ROOT/'barrier'; d.mkdir(exist_ok=True)
    (d/f'{name}.rank{RANK}').touch()
    release=d/f'{name}.go'; deadline=time.monotonic()+180
    if RANK==0:
        while len(list(d.glob(f'{name}.rank*')))<8:
            if time.monotonic()>deadline: raise TimeoutError(name)
            time.sleep(.002)
        temp=d/f'{name}.tmp';temp.write_text(str(time.monotonic_ns()+50_000_000));temp.replace(release)
    while not release.exists():
        if time.monotonic()>deadline:raise TimeoutError(name)
        time.sleep(.002)
    target=int(release.read_text())
    while time.monotonic_ns()<target:
        time.sleep(.0001)


def benchmark():
    raw, _ = read_payloads()
    topk, member, blocks, _, _, hot, expected_ready, dst, expected_bytes = create_workload(raw, 102)
    staging=torch.empty(2<<20,dtype=torch.uint8,device=DEVICE)
    ready=torch.zeros_like(member)
    prefix=torch.full((BS*WIDTH,),PAGE*PAGE_COUNT,dtype=torch.int32,device=DEVICE)
    source=RemotePlane(OFFSET,raw.shape[0]//PAGE)
    stream=torch.npu.Stream()
    expected_reads=dst.numel()
    assert expected_reads==6554
    with torch.npu.stream(stream):
        pool=UrmaGatherPool([hot,staging],library=str(NATIVE/'libkvio_urma.so'),kernel=str(NATIVE/'kernel.o'),
            endpoint=str(ROOT/(HOST+'.yaml')),device_name=os.environ['BENCH_UDMA'],remote_bytes=POOL_BYTES,
            aivs=16,window=64,completion_interval=16,max_inflight=2048,max_io=4096)
        upload(pool,raw,staging)
        def launch():
            pool.gather(topk,member,prefix,blocks,ready,key_mr=0,remote_key=source,
                        key_bytes=ROW_BYTES,page_size=PAGE,control=CONTROL)
        graphs={}
        for calls in (1,16):
            graph=torch.npu.NPUGraph()
            with pool.capture_scope(),torch.npu.graph(graph,stream=stream):
                for _ in range(calls):launch()
            graphs[calls]=graph
        ready.zero_();hot.view(torch.uint8).view(-1,ROW_BYTES).index_fill_(0,at_device(dst),0)
        before=stats(pool);pool.replay(graphs[1]);after=stats(pool)
        assert delta(before,after,0)==expected_reads
        torch.testing.assert_close(ready.cpu(),expected_ready,rtol=0,atol=0)
        torch.testing.assert_close(hot.view(torch.uint8).view(-1,ROW_BYTES).index_select(0,at_device(dst)).cpu(),expected_bytes,rtol=0,atol=0)
        print('validated',RANK,HOST,expected_reads,delta(before,after,2),flush=True)
        for _ in range(8):pool.replay(graphs[16])
        pool.check();barrier('all-ready')
        results={}
        for mode,calls,replays,rounds in [('single',1,1,40),('sustained',16,16,24)]:
            samples=[]
            before=stats(pool)
            for n in range(rounds):
                begin,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                barrier(f'{mode}-{n:03d}')
                host_start=time.monotonic_ns();begin.record(stream)
                for _ in range(replays):pool.replay(graphs[calls])
                end.record(stream);end.synchronize();host_end=time.monotonic_ns()
                samples.append(dict(device_us=begin.elapsed_time(end)*1000,host_start_ns=host_start,host_end_ns=host_end,calls=calls*replays))
            after=stats(pool)
            assert delta(before,after,0)==expected_reads*calls*replays*rounds
            results[mode]=dict(samples=samples,queue_before=before,queue_after=after,actual_reads=delta(before,after,0),actual_cqes=delta(before,after,2))
            print('measured',RANK,mode,statistics.median(v['device_us']/v['calls'] for v in samples),flush=True)
        result=dict(rank=RANK,host=HOST,loopback=HOST=='node05',bs=BS,mtp=3,rows=BS*WIDTH,topk=TOPK,row_bytes=ROW_BYTES,
            hit_ratio=1-expected_reads/(BS*WIDTH*TOPK),read_wqes_per_call=expected_reads,cqes_per_call=delta(before,after,2)/(calls*replays*rounds),
            payload_bytes_per_call=expected_reads*ROW_BYTES,aivs=16,window=64,completion_interval=16,max_inflight=2048,
            pool_bytes=POOL_BYTES,remote_offset=OFFSET,validated_bytes=True,validated_ready=True,results=results)
        (ROOT/f'rank{RANK}.json').write_text(json.dumps(result,indent=2)+'\n')
        for graph in graphs.values():graph.reset()
        pool.close()

benchmark()
