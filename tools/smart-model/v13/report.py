import json
from pathlib import Path
from statistics import mean, median


def load(k):
    return json.loads(Path(k + ".json").read_text())


d = load("ordered-holdout")
a = load("independent-ablation")
names = list(d)
s = ["149000", "149100", "149200"]


def avg(k, t, m="ndcg"):
    return mean(d[k][i]["scores"][t][m] for i in s)


def table(header, rows):
    return "\n".join(
        [
            "| "
            + " | ".join(str(v) if not isinstance(v, float) else f"{v:.5f}" for v in x)
            + " |"
            for x in [header, ["---"] * len(header), *rows]
        ]
    )


r = [
    "# Ordered-60 · независимые результаты",
    "Средние по трём сериям. По 240 групп на задачу. Для legacy по 720 групп на показатель. Порядок моделей соответствует файлу ordered-holdout.json.",
]
for m in ["ndcg", "pair", "regret"]:
    r += [
        "## " + m,
        table(
            ["Задача"] + names,
            [[t] + [avg(k, t, m) for k in names] for t in d["v12"][s[0]]["scores"]],
        ),
    ]
r += [
    "## Legacy",
    table(
        ["Метрика"] + names,
        [
            [t] + [mean(d[k][i]["legacy"][t] for i in s) for k in names]
            for t in d["v12"][s[0]]["legacy"]
            if t != "ladder"
        ],
    ),
]
r += [
    "## Стоимость на первой серии",
    table(
        [
            "Модель",
            "Байт",
            "Деревьев",
            "Листьев",
            "Сравнений в среднем",
            "Сумма максимальных глубин",
        ],
        [
            [k]
            + [
                d[k]["cost"][t]
                for t in (
                    "bytes",
                    "trees",
                    "leaves",
                    "mean_comparisons",
                    "max_path_bound",
                )
            ]
            for k in names
        ],
    ),
]
r += [
    "## Контрфактические пары",
    "Доля снижений при удвоении скорости и при уменьшении потерь. Остальные столбцы показывают среднее абсолютное изменение оценки при изменении одного фактора с пересчётом зависимых признаков.",
    table(
        ["Модель", "Скорость ↓", "Потери ↓", "Пик ×12", "Возраст", "Наблюдения +80"],
        [
            [k]
            + [
                mean(
                    d[k][i]["counter"][t]["down" if t in ("speed", "loss") else "mae"]
                    for i in s
                )
                for t in ["speed", "loss", "peak", "age", "evidence"]
            ]
            for k in names
        ],
    ),
]
r += [
    "## Парные разности Ordered-60 против v1.2",
    "Положительные значения означают улучшение, включая regret. Интервалы 95% точечные. Holm применяется к одностороннему тесту неухудшения. При постоянной разности p принято равным 1.",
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
            [k, v["gain"], *v["ci"], v["worst"], v["fraction_worse"], v["holm"]]
            for k, v in d["ordered-60"]["statistics"].items()
        ],
    ),
]
r += [
    "## Абляции до округления и слияния",
    "Из полного решения Decay исключено одно слагаемое цели при тех же ограничениях. Независимые серии 139000–139200. Положительные значения означают преимущество полной цели. Эти значения не доказывают уникальный вклад признака.",
    table(
        ["Исключено", "Δ NDCG", "Δ pair", "Снижение regret"],
        [
            [t]
            + [
                mean(
                    (a["full"][i]["scores"][t][m] - a[t][i]["scores"][t][m])
                    * (-1 if m == "regret" else 1)
                    for i in a[t]
                )
                for m in ["ndcg", "pair", "regret"]
            ]
            for t in a
            if t != "full"
        ],
    ),
]
perf = load("hardware/perf")
r += [
    "## Keenetic ARM64",
    "Медианы трёх отдельных процессов на модель. CPU за прогноз в наносекундах. RSS в КиБ.",
    table(
        ["Метрика", "v1.2", "Ordered", "Разница, %"],
        [
            [t, *v, 100 * (v[1] / v[0] - 1)]
            for t in (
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
            )
            for v in [
                [
                    median(x[t] for x in perf if x["model"] == k)
                    for k in ["v12", "ordered"]
                ]
            ]
        ],
    ),
]
r += [
    "## Локальный SOCKS-тест",
    "Во второй фазе A отвечает 503. В третьей оба маршрута снова доступны. Время в мкс только для успешных запросов.",
    table(
        ["Модель", "Фаза", "Успех", "Ошибки", "A", "B", "Медиана"],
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
            for k, rows in load("hardware/net").items()
            for x in rows
        ],
    ),
]
Path("RESULTS.md").write_text("\n\n".join(r) + "\n", encoding="utf8")
