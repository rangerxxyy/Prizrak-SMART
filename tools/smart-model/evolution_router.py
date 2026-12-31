import os

import paramiko

s = paramiko.SSHClient()
s.load_system_host_keys(os.path.expanduser("~/.ssh/known_hosts"))
s.connect(
    os.environ["ROUTER_HOST"],
    username="root",
    password=os.environ["ROUTER_PASSWORD"],
    look_for_keys=False,
    allow_agent=False,
    timeout=6,
)


def call(c):
    _, o, e = s.exec_command(c)
    a = o.read().decode()
    print(a, e.read().decode(), flush=True)
    assert o.channel.recv_exit_status() == 0
    return a.strip()


import re
import sys
from pathlib import Path

exe, out = map(Path, sys.argv[1:3])
d = call("mktemp -d /tmp/evidence.XXXXXX")
assert re.fullmatch("/tmp/evidence[.][a-zA-Z0-9]+", d)


def upload(path, name):
    i, o, _e = s.exec_command("cat > " + d + "/" + name)
    with path.open("rb") as f:
        while block := f.read(262144):
            i.channel.sendall(block)
    i.channel.shutdown_write()
    assert o.channel.recv_exit_status() == 0


try:
    upload(exe, "test")
    prefix = (
        "cd "
        + d
        + " && chmod 700 test && export GOMAXPROCS=1 EVIDENCE_MODEL=model EVIDENCE_VEC=rows && "
    )
    if any(k in sys.argv for k in ("physical", "bulk", "fifo", "blind")):
        kind = sys.argv[3]
        if kind == "blind":
            prefix += "EV_BLIND=1 "
        if kind == "bulk":
            prefix += "EV_BULK=1 "
        _, o, e = s.exec_command(
            prefix
            + (
                "EV_FIFO=1 ./test -test.run=^TestQueue$ -test.v"
                if kind == "fifo"
                else "EV_PHYS=1 ./test -test.run=^TestPhysical$ -test.v"
            )
        )
        with (out / (kind + ".csv")).open("x") as f:
            for line in o:
                if line.count(",") == 13:
                    f.write(line)
                    f.flush()
                else:
                    print(line.strip(), flush=True)
        assert o.channel.recv_exit_status() == 0
    elif "active" in sys.argv:
        upload(out / "Balanced.bin", "model")
        upload(out.parent / "active.vec", "rows")
        call(prefix + "./test -test.run=^TestEvidence$ -test.v")
    else:
        for name in (
            ["baseline", "Balanced", "Balanced", "baseline"]
            if "paired" in sys.argv
            else ["baseline", "Lite", "Balanced", "Quality"]
        ):
            print(name, flush=True)
            upload(
                Path("tools/smart-model/releases/Model-smart-v4.3-lite.bin")
                if name == "baseline"
                else out / (name + ".bin"),
                "model",
            )
            upload(out.parent / (name + ".vec"), "rows")
            call(
                prefix
                + "./test -test.run=^TestEvidence$ -test.v && ./test -test.run=^$ -test.bench=^BenchmarkEvidence$ -test.benchtime=500ms -test.count=5"
            )
finally:
    call("cd " + d + " && rm -f test rows model && rmdir " + d)
    s.close()
