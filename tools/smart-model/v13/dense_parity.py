import os
import struct
import subprocess
import sys
from pathlib import Path

from cohorts import Model, group

out = Path("out")
out.mkdir(exist_ok=True)
subprocess.run([sys.executable, "dense_overlay.py"], check=True)
env = dict(os.environ, GOFLAGS="-overlay=" + str((out / "dense.json").resolve()))
subprocess.run([sys.executable, "parity.py", "clock", "local"], env=env, check=True)
x, _ = group(516001, "cold", 4400)
p = Model("finalists/clock.bin").predict(x)
active = (p != Model("finalists/local.bin").predict(x)).sum()
print("active", active)
assert active > 30000
with (out / "parity_v12_100k.bin").open("wb") as f:
    f.write(struct.pack("<II", len(x), 30))
    f.write(x.astype("<f8").tobytes())
    f.write(p.astype("<f8").tobytes())
import shutil

shutil.copyfile("finalists/clock.bin", out / "Model-v12_prmc.bin")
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
    cwd="../../..",
    env=dict(env, SMART_NEXTGEN_DIR=str(out.resolve()), SMART_PARITY_PREFIX="v12"),
    text=True,
)
print(log)
assert "exact_ieee754=110000/110000 max_abs=0.000e+00" in log
