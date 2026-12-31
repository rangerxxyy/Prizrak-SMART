# Prizrak SMART

Компактная модель LightGBM для автоматического выбора прокси в [Prizrak-Core](https://github.com/rangerxxyy/Prizrak-Core) и совместимых сборках mihomo с поддержкой групп `smart`.

**57 деревьев · 95,6 КиБ**

[Скачать модель](https://github.com/rangerxxyy/Prizrak-SMART/releases/latest/download/Model-SMART.bin) · [Релизы](https://github.com/rangerxxyy/Prizrak-SMART/releases)

---

## Быстрое подключение

Добавьте параметры `lgbm-*` в корень `config.yaml`, а группу `Smart [AUTO]` — в раздел `proxy-groups`:

```yaml
lgbm-auto-update: true
lgbm-update-interval: 168
lgbm-url: "https://github.com/rangerxxyy/Prizrak-SMART/releases/latest/download/Model-SMART.bin"

proxy-groups:
  - name: "Smart [AUTO]"
    type: smart
    icon: "https://cdn-icons-png.flaticon.com/512/18263/18263538.png"
    url: "http://cp.cloudflare.com/generate_204"
    interval: 234
    hidden: true
    include-all: true
    exclude-filter: "🇷🇺"
    uselightgbm: true
```

Перезагрузите конфигурацию и укажите `"Smart [AUTO]"` в нужном селекторе или правиле маршрутизации.

> **Совет:** модель проверяет обновления каждые **168 часов**, а ссылка всегда ведёт на актуальный стабильный релиз. Чтобы показывать группу в веб-интерфейсе, замените `hidden: true` на `hidden: false`.

### Ручное обновление по SSH

Чтобы не ждать автообновления, выполните на роутере:

```sh
curl -fsSL -o /opt/etc/mihomo/Model.bin.new "https://github.com/rangerxxyy/Prizrak-SMART/releases/latest/download/Model-SMART.bin" && mv /opt/etc/mihomo/Model.bin.new /opt/etc/mihomo/Model.bin && mihomo -t -d /opt/etc/mihomo && xkeen -restart
```

Или просто сбросьте текущий файл, чтобы mihomo скачал актуальную версию сам по `lgbm-url`:

```sh
rm -f /opt/etc/mihomo/Model.bin && xkeen -restart
```

---

## Почему Prizrak SMART лучше `Model-large.bin`

Модель работает с 30 стандартными признаками. При оценке коротких TCP-загрузок она сопоставляет пиковую скорость с объёмом и длительностью передачи. Краткий всплеск скорости сам по себе не даёт маршруту преимущества.

### Ресурсы и скорость

| Показатель | `Model-large.bin` | **Prizrak SMART** | Разница |
|---|---:|---:|---|
| Размер файла | `25,55 МиБ` | **`95,6 КиБ`** | в 274 раза меньше |
| Деревьев | `534` | **`57`** | −89,3% |
| Листьев | `244 508` | **`1 156`** | −99,5% |
| Удерживаемая память Go | `8,47 МиБ` | **`65,0 КиБ`** | в 133 раза меньше |
| Время оценки | `362,21 мкс` | **`6,69 мкс`** | в 54 раза быстрее |
| Совпадение Python и Go `leaves` | `100 000 / 100 000` | **`100 000 / 100 000`** | побитовое на контрольных входах |

*Замеры на Keenetic ARM64 в отдельных запусках стенда, один поток. Память модели измерена после сборки мусора. [Методика и ограничения](https://github.com/rangerxxyy/Prizrak-SMART/tree/research/tools/smart-model/balanced).*

### Качество выбора маршрутов

| Метрика | `Model-large.bin` | **Prizrak SMART** |
|---|---:|---:|
| Точность ранжирования (`NDCG@5`, `Eval-A / B / C`) | `0.9602 / 0.9733 / 0.9777` | **`0.9918 / 0.9919 / 0.9948`** |
| Попарная точность (`Pairwise Acc`) | `86,21%` | **`97,28%`** |
| Ошибка выбора (`Selection Regret`) | `0.0198` | **`0.0040`** (**в 5× ниже**) |
| Когда все узлы деградировали (`All-Degraded Regret`) | `0.0862` | **`0.0093`** (**в 9,3× ниже**) |
| Конфликт признаков (`15 мс` + потери `8–12%` vs `110 мс` + `0%`) | `77,7%` | **`100,0%`** |
| Неизвестные распределения (`OOD NDCG@5`) | `0.9435` | **`0.9863`** |
| Устойчивость к шуму измерений (`±10%`) | `0.9595` | **`0.9918`** |
| Обнаружение зависаний (`Stall TPR < 0.4`) | `0,0%` | **`100,0%`** |
| Ложные блокировки здоровых `SSH` / `WS` / `DNS` / `HTTP` | `0,0%` | **`0,0%`** |
| Ложные блокировки здоровых `High-RTT (140–500 мс)` | `0,0%` | **`0,0%`** |

### Физические тесты Linux `tc/netem`

Проверка на реальном TCP-стеке ядра Linux (по 30 независимых передач на профиль) — доля выводов проблемного узла ниже рабочего порога `AllowedWeight = 0.4`:

| Профиль сети | `Model-large.bin` | **Prizrak SMART** |
|---|---:|---:|
| `healthy_fast` (`20 мс`, `0%`, `100 Мбит/с`) | `0,0%` | **`0,0%`** |
| `high_rtt_stable` (`180 мс`, `0%`, `50 Мбит/с`) | `0,0%` | **`0,0%`** |
| `micro_loss` (`40 мс`, `1%`, `50 Мбит/с`) | `0,0%` | **`0,0%`** |
| `bufferbloat` (`220 мс`, `2%`, `5 Мбит/с`) | `0,0%` | **`100,0%`** |
| `severe_loss` (`60 мс`, `8%`, `50 Мбит/с`) | `0,0%` | **`100,0%`** |
| `near_stall` (`300 мс`, `12%`, `0.2 Мбит/с`) | `0,0%` | **`100,0%`** |

