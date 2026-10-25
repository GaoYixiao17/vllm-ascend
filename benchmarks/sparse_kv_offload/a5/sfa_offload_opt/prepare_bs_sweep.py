import json
import shlex
import shutil
import sys
from pathlib import Path

node, bs = sys.argv[1], int(sys.argv[2])
assert bs in [16, 24, 32]
r = Path("/experiment" if node == "112" else "/tmp/dp16-validation-20261025")
old = r / "replay-sfa-opt-timed-dp16-v2-20261026"
new = r / f"replay-sfa-opt-bs{bs}-dp16-v2-20261026"
new.mkdir()
shutil.copytree(old / "bootstrap", new / "bootstrap", ignore=shutil.ignore_patterns("__pycache__"))
for p in (new / "bootstrap").rglob("*.py"):
    p.write_text(p.read_text().replace(str(old), str(new)))
a = json.loads((old / "command.json").read_text())
blocks = bs * 552
for k, v in [
    ("--port", 8936),
    ("--data-parallel-rpc-port", 30026),
    ("--max-num-seqs", bs),
    ("--max-num-batched-tokens", bs * 4),
    ("--num-gpu-blocks-override", blocks),
]:
    a[a.index(k) + 1] = str(v)
k = json.loads(a[a.index("--additional-config") + 1])
k["sparse_kv_offload_config"]["dram_size_per_dp_GB"] = bs * 4
a[a.index("--additional-config") + 1] = json.dumps(k)
k = json.loads(a[a.index("--compilation-config") + 1])
k["cudagraph_capture_sizes"] = [bs, bs * 4]
a[a.index("--compilation-config") + 1] = json.dumps(k)
k = json.loads(a[a.index("--kv-transfer-config") + 1])
k["kv_port"] = 44280
a[a.index("--kv-transfer-config") + 1] = json.dumps(k)
(new / "command.json").write_text(json.dumps(a, indent=2) + "\n")
s = (old / "launch.sh").read_text().replace(str(old), str(new))
s = "\n".join(x for x in s.splitlines() if not x.startswith("exec "))
(new / "launch.sh").write_text(s + "\nexport VLLM_PORT=57110 VLLM_DP_MASTER_PORT=57210\nexec " + shlex.join(a) + "\n")
k = json.loads((old / "experiment.json").read_text())
k.update(case=new.name, local_bs=bs, global_bs=bs * 16, num_blocks=blocks, cpu_pool_gib=bs * 4)
(new / "experiment.json").write_text(json.dumps(k, indent=2) + "\n")
print(new)

# Drop only this model's clean file pages after every rank has loaded weights.
staged = (r / "runner16-opt/staged_kv_restore.py").read_text()
needle = "            torch.distributed.barrier(group=group.cpu_group)\n            import fcntl"
replacement = """            torch.distributed.barrier(group=group.cpu_group)
            if group.rank_in_group % 8 == 0:
                from pathlib import Path
                import json
                before = Path('/proc/meminfo').read_text()
                files = []
                for model_file in Path('/mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4').glob('*.safetensors'):
                    fd = os.open(model_file, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                    files.append(str(model_file))
                (LOG_ROOT / 'model-cache-release.json').write_text(json.dumps(
                    {'files': files, 'before': before, 'after': Path('/proc/meminfo').read_text()},
                    indent=2,
                ))
            torch.distributed.barrier(group=group.cpu_group)
            import fcntl"""
assert staged.count(needle) == 1
staged = staged.replace(needle, replacement)
(new / "bootstrap/staged_kv_restore.py").write_text(staged)
