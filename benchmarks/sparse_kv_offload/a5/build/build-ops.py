import hashlib
import shutil
import subprocess
from pathlib import Path

import regex as re

original = Path("/vllm-workspace/vllm-ascend/csrc")
source = original  # Reuse generated A5 kernel objects.
header = source / "attention/dsa_lookup_update/op_kernel/dsa_lookup_update_common.h"
text = header.read_text()
if "__builtin_trap();" in text:
    backup = Path("/workspace/mxfp4-offload/dsa_lookup_update_common.original.h")
    if not backup.exists():
        backup.write_text(text)
    header.write_text(
        text.replace(
            "__builtin_trap();",
            "// CANN 9.1 SIMT trap, matching the SDK implementation.\n        *((volatile uint8_t __gm__*)-1) = 0;",
        )
    )
generated = source / "build/binary/ascend950/src/dsa_lookup_update/op_kernel/dsa_lookup_update_common.h"
if generated.exists():
    shutil.copy2(header, generated)
# Header changes are not dependencies of the generated OPC completion stamps.
# Synchronize the source copy and invalidate only this operator when needed.
fp8_header = source / "attention/sfa_offload/sfa_offload_c8/op_kernel/arch35/sfa_offload_c8_service_vector_mla.h"
fp8_generated = source / "build/binary/ascend950/src/sfa_offload_c8/op_kernel/arch35" / fp8_header.name

fingerprint = hashlib.sha256(fp8_header.read_bytes()).hexdigest()
stamp = Path("/workspace/mxfp4-offload/sfa-c8-build-source.sha256")
if not stamp.exists() or stamp.read_text().strip() != fingerprint:
    if fp8_generated.exists():
        shutil.copy2(fp8_header, fp8_generated)
    # Remove old objects too: OPC wrappers otherwise accept stale objects after a compiler failure.
    binaries = source / "build/binary/ascend950/bin/sfa_offload_c8"
    if binaries.exists():
        shutil.rmtree(binaries)
    for done in (source / "build/binary/ascend950/gen").glob("sfa_offload_c8_ascend950_*.done"):
        done.unlink()
cache = (original / "build/CMakeCache.txt").read_text()
line = next(x for x in cache.splitlines() if x.startswith("ASCEND_OP_NAME:STRING="))
ops = list(
    dict.fromkeys(n for n in re.split("[,;]", line.split("=", 1)[1]) if n and n != "grouped_matmul_swiglu_quant_v2")
)
if "dsa_lookup_update" not in ops:
    ops.append("dsa_lookup_update")
Path("/workspace/mxfp4-offload/selected-ops.txt").write_text("\n".join(ops) + "\n")
subprocess.run(
    ["bash", "build.sh", "--pkg", "--soc=ascend950", "--ops=" + ",".join(ops), "-j8"], cwd=source, check=True
)
installers = list((source / "build").glob("cann-ops-transformer*.run"))
assert len(installers) == 1, installers
subprocess.run(["bash", str(installers[0]), "--install-path=/workspace/mxfp4-offload/opp"], check=True)

stamp.write_text(fingerprint + "\n")
