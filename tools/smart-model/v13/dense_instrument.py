import json
from pathlib import Path

p = Path("../../../../core14/component/smart/lightgbm").resolve()
s = (p / "lightgbm.go").read_text()
s = s.replace(
    "m := &WeightModel{}",
    "m := &WeightModel{}\n initial:=rss()\n started:=time.Now()",
    1,
).replace(
    "smartModel = m",
    'probe(m,os.Getenv("PROBE_CSV"),initial,started)\n smartModel = m',
    1,
)
assert "probe(m," in s
Path("out/probed.go").write_text(s)
Path("out/prod.json").write_text(
    json.dumps(
        {
            "Replace": {
                str(p / "lightgbm.go"): str(Path("out/probed.go").resolve()),
                str(p / "production_probe.go"): str(Path("lab/probe.gotxt").resolve()),
            }
        }
    )
)
