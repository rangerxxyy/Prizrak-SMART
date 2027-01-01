import json
from pathlib import Path
from statistics import mean, median


def load(name):
    return json.loads(Path(name + ".json").read_text())


def table(header, rows):
    return "\n".join(
        "| "
        + " | ".join(str(v) if not isinstance(v, float) else f"{v:.6f}" for v in row)
        + " |"
        for row in [header, ["---"] * len(header), *rows]
    )


r = ["# Legacy, OOD и выбор среди деградировавших маршрутов"]
metrics = ["ndcg", "pair", "regret", "ad", "ood"]
for k in ("uplink", "volume"):
    d = load(k + "-results")
    seeds = list(load(k + "-shift"))
    r += [
        f"## {k} · {seeds[0]}–{seeds[-1]}",
        table(
            ["Модель", *metrics],
            [
                [name] + [mean(v[s]["legacy"][m] for s in seeds) for m in metrics]
                for name, v in d.items()
            ],
        ),
        table(
            ["Seed", *metrics, "Veto", "Переходы"],
            [
                [s]
                + [d[k][s]["legacy"][m] for m in metrics]
                + [len(d[k][s]["veto"]), sum(d[k][s]["flips"])]
                for s in seeds
            ],
        ),
        "Парные изменения относительно TV-Swift. Для regret и ad положительное значение означает снижение ошибки. Интервалы 95% по 4000 групповым bootstrap-выборкам. Поправка Holm применяется к p неухудшения по всем задачам кандидата, не к интервалам.",
        table(
            [
                "Метрика",
                "Улучшение",
                "Низ",
                "Верх",
                "Худшая группа",
                "Доля ухудшений",
                "p Holm",
            ],
            [
                [m, v["gain"], *v["ci"], v["worst"], v["fraction_worse"], v["holm"]]
                for m, v in d[k]["statistics"].items()
                if m.startswith("legacy.")
            ],
        ),
    ]
r += [
    "## Остальные задачи на серии Volume",
    table(
        ["NDCG@5", *d],
        [
            [task]
            + [mean(v[s]["scores"][task]["ndcg"] for s in seeds) for v in d.values()]
            for task in d["volume"][seeds[0]]["scores"]
        ],
    ),
]
perf = load("hardware/routes-perf")
net = load("hardware/routes-net")
r += [
    "## Keenetic ARM64",
    "Медианы трёх отдельных запусков по 2000 строк. Порядок TV, Uplink, Volume / Volume, TV, Uplink / Uplink, Volume, TV.",
    table(
        ["Измерение", *net],
        [
            [m] + [median(x[m] for x in perf if x["model"] == k) for k in net]
            for m in [
                "rss_delta_kb",
                "go_heap_retained_kb",
                "mean_ns_batched",
                "median_ns_timed",
                "p95_ns_timed",
                "p99_ns_timed",
                "cpu_ns_per_predict_1g",
                "allocs_per_op_transform_predict",
                "throughput_1g_per_sec",
            ]
        ],
    ),
    table(
        ["Модель", "Фаза", "Успех", "Ошибки", "A", "B", "Медиана мкс"],
        [
            [
                k,
                x["phase"],
                len(x["us"]),
                x["failed"],
                x["A"],
                x["B"],
                median(x["us"]) if x["us"] else "—",
            ]
            for k, rows in net.items()
            for x in rows
        ],
    ),
]
Path("ROUTES-RESULTS.md").write_text("\n\n".join(r) + "\n", encoding="utf8")
