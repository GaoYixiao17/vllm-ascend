import json
import os
import runpy
import sys
from pathlib import Path

r = Path("/tmp/dp16-validation-20261025")
(r / "coord-opt.pid").write_text(str(os.getpid()))
(r / "coord/control.json").write_text(json.dumps({"label": "sfa-opt-startup", "bs": 12, "profile": False}))
sys.argv = [str(r / "coord_server.py"), str(r / "coord")]
runpy.run_path(str(r / "coord_server.py"), run_name="__main__")
