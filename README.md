# Prizrak SMART

Компактная модель LightGBM для автоматического выбора прокси в [Prizrak-Core](https://github.com/rangerxxyy/Prizrak-Core) и совместимых сборках mihomo с поддержкой групп `smart`.

**v1.2 · PairwiseAligned · 60 деревьев · 99,25 КиБ**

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

## Что изменилось в v1.2

При выборе маршрута для TCP-загрузок модель учитывает время передачи и сопоставляет скорость с объёмом данных. Для устойчивых соединений добавлена поправка на основе попарного сравнения маршрутов. Формат модели и пример настройки остаются прежними.

### Keenetic ARM64

| Показатель | Large | v1.1 | v1.2 |
|---|---:|---:|---:|
| Размер, байт | 26787747 | 97922 | 101632 |
| CPU на прогноз, мкс | 578.12 | 6.91 | 7.28 |
| P95 прогноза, мкс | 736.31 | 8.08 | 8.54 |
| Прирост RSS, КиБ | 12928 | 640 | 680 |

На 6 118 записях SMART порядок узлов и решения по порогу 0,4 совпали с v1.1. Обработка одного прогноза потребовала немного больше CPU. Результаты для UDP ограничены десятью записями.

[Подробный отчёт, сетевой тест и ограничения](docs/v1.2.md) · [SHA-256](sha256sums.txt)
