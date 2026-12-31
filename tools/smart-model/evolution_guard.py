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
required = (
    ["baseline", "Balanced"]
    if "--supported" in sys.argv
    else ["baseline", "Lite", "Balanced", "Quality"]
)
if set(required) != set(audit["models"]) or requested not in required:
    raise SystemExit("Incomplete comparison")
for name in required:
    m = audit["models"][name]
    if (
        sha(inc if name == "baseline" else directory / (name + ".bin")) != m["sha"]
        or m["parity"] != 100000
    ):
        raise SystemExit("Hash or parity mismatch")
if (
    "--supported" in sys.argv
    and audit["models"]["Balanced"].get("activeParity") != 100000
):
    raise SystemExit("Missing active parity")
if "--supported" in sys.argv and requested == "Balanced":
    legacy = json.loads((directory / "legacy.json").read_text())
    if (
        legacy["sha"] != audit["models"][requested]["sha"]
        or audit["models"][requested].get("replayed") != 12
    ):
        raise SystemExit("Missing legacy checks or cohort replay")
target = audit["models"][requested]
if requested not in audit["eligible"] or target["veto"]:
    print("REJECT", requested, sorted({v.split("/")[-1] for v in target["veto"]}))
    sys.exit(1)
print("KEEP" if requested == "baseline" else "ELIGIBLE", requested)
