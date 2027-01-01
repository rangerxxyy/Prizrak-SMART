import json
from pathlib import Path
from statistics import median

import numpy as np


def read(p):
    return json.loads(Path(p + ".json").read_text())


names = ["large", "v12", "local", "clock"]
lines = ["# SMART v1.3.1 · Clock", ""]


def row(label, vs):
    lines.append("| " + label + " | " + " | ".join(str(v) for v in vs) + " |")


def section(label):
    lines.extend(["", "## " + label, ""])
    row("Показатель", ["Large", "v1.2", "Local", "Clock"])
    lines.append("|---|---:|---:|---:|---:|")


def flatten(a, p=""):
    out = {}
    for k, v in a.items():
        if isinstance(v, dict):
            out.update(flatten(v, p + k + "."))
        elif isinstance(v, list):
            for j, num in enumerate(v):
                if isinstance(num, (int, float)):
                    out[p + k + str(j)] = num
        elif isinstance(v, (int, float)):
            out[p + k] = v
    return out


for phase in ("fresh", "known"):
    d = read("candidate-" + phase)
    if phase == "known":
        ref = read("base-known")
        for s, a in ref["local"].items():
            if s.isdigit():
                assert a == d["local"][s]
        d.update(ref)
    section("Пять новых серий" if phase == "fresh" else "30 известных серий")
    vals = [[flatten(r) for s, r in d[n].items() if s.isdigit()] for n in names]
    for key in vals[0][0]:
        if key.startswith("flips"):
            continue
        row(key, [f"{np.mean([a[key] for a in v]):.7f}" for v in vals])
    for key in ("legacy.ad", "legacy.regret", "legacy.pair", "legacy.ndcg"):
        row(
            "Худшая серия " + key,
            [
                f"{(max if key.endswith(('ad', 'regret')) else min)(a[key] for a in v):.7f}"
                for v in vals
            ],
        )
    if phase == "fresh":
        section("Архитектура")
        for k in d["local"]["cost"]:
            row(k, [d[n]["cost"][k] for n in names])
r = read("hardware/special-perf")
section("Keenetic ARM64 · медианы")
for k, v in r[0].items():
    if type(v) in (float, int) and not k.startswith("soak"):
        row(k, [round(median(t[k] for t in r if t["model"] == n), 4) for n in names])
if Path("hardware/special-net.json").exists():
    net = read("hardware/special-net")
    for i in range(3):
        for k in ["A", "B", "failed", "rejects_total"]:
            row(f"Фаза {i} · {k}", [net[n][i][k] for n in names])
        for q in (50, 95, 99):
            row(
                f"Фаза {i} · P{q} мкс",
                [round(np.percentile(net[n][i]["us"], q), 2) for n in names],
            )
section("Шум пика · 10 000 примеров")
for name, v in read("special-noise").items():
    for k in ("mae", "p99", "worst"):
        row(name + " " + k, [round(v[n][k], 8) for n in names])
Path("SPECIAL-TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf8")
