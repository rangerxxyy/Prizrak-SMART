import struct
from pathlib import Path

from cohorts import Model, group, np

out = Path("out")
out.mkdir(exist_ok=True)
for k in ("clock", "local"):
    model = Model("finalists/" + k + ".bin")
    rng = np.random.default_rng(43300)
    cold, _ = group(516001, "cold", 4400)
    grid = rng.normal(size=(110000, 30)) * 10
    for i in range(30):
        grid[i * 6 : i * 6 + 6, i] = [
            np.inf,
            -np.inf,
            np.nan,
            -1,
            0,
            np.nextafter(0, 1),
        ]
    x = np.vstack((cold, grid))
    pred = model.predict(x)
    with (out / (k + ".dat")).open("wb") as f:
        f.write(struct.pack("<II", len(x), 30))
        f.write(x.astype("<f8").tobytes())
        f.write(pred.astype("<f8").tobytes())
    print(k, len(x))
