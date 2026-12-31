"""Fail closed when a requested replacement lacks acceptance evidence."""

import json
import sys
from pathlib import Path

from evolution import inc, sha

directory = Path(sys.argv[1])
requested = sys.argv[2]
audit = json.loads((directory / "audit.json").read_text())
if requested not in ["baseline", "Lite", "Balanced", "Quality"]:
    raise SystemExit("Unknown model")
for name in ["baseline", "Lite", "Balanced", "Quality"]:
    m = audit["models"][name]
    if (
        sha(inc if name == "baseline" else directory / (name + ".bin")) != m["sha"]
        or m["parity"] != 100000
    ):
        raise SystemExit("Hash or parity mismatch")
target = audit["models"][requested]
if requested not in audit["eligible"] or target["veto"]:
    print("REJECT", requested, sorted({v.split("/")[-1] for v in target["veto"]}))
    sys.exit(1)
print("KEEP" if requested == "baseline" else "ELIGIBLE", requested)
