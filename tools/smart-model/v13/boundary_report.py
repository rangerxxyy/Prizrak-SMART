import json
import sys

prefix = "tv" if "--tv" in sys.argv else "boundary"
from pathlib import Path
from statistics import mean

s = json.loads(Path(prefix + "-shift.json").read_text())
d = json.loads(Path(prefix + "-results.json").read_text())


def table(names, rows):
    return "\n".join(
        "| "
        + " | ".join(str(x) if not isinstance(x, float) else f"{x:.5f}" for x in row)
        + " |"
        for row in [names, ["---"] * len(names), *rows]
    )


out = [
    "# Пороги потерь · независимая проверка",
    "Проверены все разбиения по текущей доле потерь в открытом интервале (0, 1%). Для каждого порога меняется только текущая доля потерь на ±10⁻¹⁰, накопленная доля фиксирована на 0,1%. В каждой серии по 150 наблюдений Bulk, Cold, Idle и Uncertainty. Максимумы эмпирические. Вариация — средняя сумма абсолютных скачков вдоль всей оси.",
]
rows = []
for k in next(iter(s.values()))["sweep"]:
    a = [r["sweep"][k] for r in s.values()]
    rows.append(
        [
            k,
            max(v["max_abs"][v["cuts"].index(0.002)] for v in a),
            max(v["worst"] for v in a),
            max(v["worst_up"] for v in a),
            mean(v["mean_total_variation"] for v in a),
            sum(r["shift"][k]["flips"] for r in s.values()),
        ]
    )
out.append(
    table(
        [
            "Модель",
            "На 0,2%",
            "Максимум",
            "Рост при увеличении потерь",
            "Вариация",
            "Смены решения на сдвиге",
        ],
        rows,
    )
)
for m in ("ndcg", "pair", "regret"):
    out += [
        "## " + m,
        table(
            ["Задача"] + list(d),
            [
                [task] + [mean(v[i]["scores"][task][m] for i in s) for v in d.values()]
                for task in d["ordered"][next(iter(s))]["scores"]
            ],
        ),
    ]
out += [
    "## Стоимость и проверки",
    "Сравнения на первой серии. Инверсии и чувствительность к пикам усреднены по трём сериям. Число veto и переходов через 0,4 относительно v1.2.",
    table(
        [
            "Модель",
            "Байт",
            "Деревья",
            "Сравнения",
            "Инверсии",
            "Пик ×12",
            "Veto",
            "Переходы",
        ],
        [
            [
                k,
                v["cost"]["bytes"],
                v["cost"]["trees"],
                v["cost"]["mean_comparisons"],
                mean(v[i]["counter"]["speed"]["down"] for i in s),
                mean(v[i]["counter"]["peak"]["mae"] for i in s),
                sum(len(v[i]["veto"]) for i in s),
                sum(sum(v[i]["flips"]) for i in s),
            ]
            for k, v in d.items()
        ],
    ),
]
Path("TV.md" if prefix == "tv" else "BOUNDARIES.md").write_text(
    "\n\n".join(out) + "\n", encoding="utf8"
)
