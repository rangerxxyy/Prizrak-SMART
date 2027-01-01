import json
from pathlib import Path

p = Path("../../../component/smart/lightgbm").resolve()
mapping = {}
for name in ["router_bench_test.go", "bench_nextgen_test.go"]:
    src = p / name
    s = (
        src.read_text().replace(
            "leaves.LGEnsembleFromFile(model, false)", "loadDense(model, false)", 1
        )
        if name.startswith("router")
        else src.read_text().replace(
            "leaves.LGEnsembleFromFile(modelPath, false)",
            "loadDense(modelPath, false)",
            1,
        )
    )
    if name.startswith("router"):
        s = s.replace("tf.ApplyTransforms(buf)", "denseApply(tf,buf)").replace(
            "tf.ApplyTransforms(local)", "denseApply(tf,local)"
        )
    dest = Path("out", name).resolve()
    dest.write_text(s)
    mapping[str(src)] = str(dest)
Path("out/dense.json").write_text(json.dumps({"Replace": mapping}))
