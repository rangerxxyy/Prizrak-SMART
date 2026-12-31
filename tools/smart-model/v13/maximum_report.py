import json
from pathlib import Path
from statistics import mean, median


def load(k):
    return json.loads(Path(k + ".json").read_text())


d = load("maximum-results")
extra = load("maximum-shift")
s = list(extra)
names = list(d)


def table(header, rows):
    return "\n".join(
        [
            "| "
            + " | ".join(str(v) if not isinstance(v, float) else f"{v:.5f}" for v in x)
            + " |"
            for x in [header, ["---"] * len(header), *rows]
        ]
    )


def compare(title, metrics, get):
    r.extend(
        [
            "## " + title,
            table(
                ["Метрика"] + names,
                [[m] + [mean(get(k, i, m) for i in s) for k in names] for m in metrics],
            ),
        ]
    )


r = [
    "# Maximum · независимые измерения",
    "Средние по трём новым сериям. В каждой основной задаче 240 групп по 25 маршрутов суммарно. Pair исключает группы без сопоставимых пар согласно протоколу, для legacy сохранена исходная формула. Для regret меньше означает лучше.",
]
for metric in ("ndcg", "pair", "regret"):
    compare(
        metric,
        d["ordered"][s[0]]["scores"],
        lambda k, i, m, metric=metric: d[k][i]["scores"][m][metric],
    )
compare(
    "Legacy",
    [m for m in d["ordered"][s[0]]["legacy"] if m != "ladder"],
    lambda k, i, m: d[k][i]["legacy"][m],
)
r += [
    "## Размер и сложность",
    "Среднее число сравнений на первой серии. Верхняя оценка пути равна сумме максимальных глубин.",
    table(
        [
            "Модель",
            "Байт",
            "Деревья",
            "Листья",
            "Среднее",
            "Верхняя оценка",
            "Макс. глубина",
        ],
        [
            [k]
            + [
                d[k]["cost"][v]
                for v in (
                    "bytes",
                    "trees",
                    "leaves",
                    "mean_comparisons",
                    "max_path_bound",
                    "deepest",
                )
            ]
            for k in names
        ],
    ),
]
compare(
    "Контрфактические пары",
    ["speed", "loss", "age", "peak", "evidence"],
    lambda k, i, m: d[k][i]["counter"][m]["down" if m in ("speed", "loss") else "mae"],
)
r += [
    "Speed и loss показывают долю снижений оценки при ускорении и уменьшении потерь. Остальные строки показывают среднюю абсолютную разность. Peak соответствует ×12."
]
compare(
    "Сдвиг распределения, NDCG",
    ["udp_game", "alternate_prior", "cold_shift", "bulk_shift", "stale_shift"],
    lambda k, i, m: extra[i][k][m]["ndcg"],
)
compare(
    "Шум и границы, среднее абсолютное изменение",
    ["uniform", "lognormal", "pareto", "x30", "0.002", "0.007"],
    lambda k, i, m: extra[i][k][m]["mae"],
)
compare(
    "Синхронный пересчёт скорости, доля инверсий",
    ["speed_sync"],
    lambda k, i, m: extra[i][k][m]["down"],
)
for k in ("swift", "ramp"):
    r += [
        "## " + k + " против Ordered-60",
        "Положительная разность означает улучшение. Непоправленные 95% интервалы парного bootstrap, p Holm для неухудшения. Нулевая дисперсия консервативно даёт p=1.",
        table(
            [
                "Метрика",
                "Разность",
                "Низ",
                "Верх",
                "Худшая группа",
                "Доля ухудшений",
                "p Holm",
            ],
            [
                [a, v["gain"], *v["ci"], v["worst"], v["fraction_worse"], v["holm"]]
                for a, v in d[k]["statistics"].items()
            ],
        ),
    ]
perf = load("hardware/max-perf")
net = load("hardware/max-net")
r += [
    "## Keenetic ARM64",
    "Медианы трёх запусков в отдельных процессах. Порядок Ordered, Swift, Ramp / Ramp, Ordered, Swift / Swift, Ramp, Ordered.",
    table(
        ["Показатель", *net],
        [
            [m] + [median(x[m] for x in perf if x["model"] == k) for k in net]
            for m in [
                "load_ms",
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
Path("MAXIMUM-RESULTS.md").write_text("\n\n".join(r) + "\n", encoding="utf8")
