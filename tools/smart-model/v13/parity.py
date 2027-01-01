import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cohorts import Model, sha

root = Path(__file__).resolve().parents[3]
for k, h in (
    json.loads(Path("special-freeze.json").read_text())
    | json.loads(Path("local-freeze.json").read_text())
    | json.loads(Path("tier-freeze.json").read_text())
    | json.loads(Path("reserve-freeze.json").read_text())
    | json.loads(Path("tail-freeze.json").read_text())
    | json.loads(Path("volume-freeze.json").read_text())
    | json.loads(Path("uplink-freeze.json").read_text())
    | json.loads(Path("routes-freeze.json").read_text())
    | json.loads(Path("tv-freeze.json").read_text())
    | json.loads(Path("boundary-freeze.json").read_text())
    | json.loads(Path("prune-freeze.json").read_text())
    | json.loads(Path("maximum-freeze.json").read_text())
    | json.loads(Path("freeze.json").read_text())
    | json.loads(Path("ordered-freeze.json").read_text())
).items():
    if sys.argv[1:] and k not in sys.argv[1:]:
        continue
    p = Path("finalists") / (k + ".bin")
    assert sha(p) == h and p.stat().st_size <= 112640 and Model(p).m.num_feature() == 30
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "Model-v12_prmc.bin"
        shutil.copyfile(p, target)
        subprocess.run(
            [sys.executable, "../v12_go_parity_data.py", target, d], check=True
        )
        log = subprocess.check_output(
            [
                "go",
                "test",
                "./component/smart/lightgbm",
                "-run",
                "^TestNextGenParity100k$",
                "-count=1",
                "-v",
            ],
            cwd=root,
            env=dict(os.environ, SMART_NEXTGEN_DIR=d, SMART_PARITY_PREFIX="v12"),
            text=True,
        )
        print(k, h, log, flush=True)
        assert "exact_ieee754=110000/110000 max_abs=0.000e+00" in log
