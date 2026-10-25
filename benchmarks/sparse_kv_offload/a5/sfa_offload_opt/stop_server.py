import json
import os
import signal
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
pid = int((out / "server.pid").read_text())
records = []
for sig in [signal.SIGTERM, signal.SIGKILL]:
    try:
        os.killpg(pid, sig)
        records.append({"group": pid, "signal": int(sig)})
    except ProcessLookupError:
        break
    if sig == signal.SIGTERM:
        time.sleep(5)
(out / "stop-record.json").write_text(
    json.dumps({"own_server_group": pid, "signals": records, "time": time.time()}, indent=2) + "\n"
)
