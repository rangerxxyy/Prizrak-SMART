# Prizrak SMART

Лёгкая модель LightGBM для автоматического выбора прокси в [Prizrak-Core](https://github.com/rangerxxyy/Prizrak-Core) и совместимых сборках mihomo с поддержкой групп `smart`.

**v4.3 Lite-56** · 56 деревьев · 109 КиБ · проверена на Keenetic ARM64

[Скачать модель](https://github.com/rangerxxyy/Prizrak-SMART/releases/latest/download/Model-SMART.bin) · [Релизы](https://github.com/rangerxxyy/Prizrak-SMART/releases) · [Исследования](https://github.com/rangerxxyy/Prizrak-SMART/tree/research/tools/smart-model/evolution)

## Подключение

Добавьте три параметра `lgbm-*` в корень YAML. Если раздел `proxy-groups` уже есть, добавьте в него только группу `Smart [AUTO]`.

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

Перезагрузите конфигурацию и укажите `Smart [AUTO]` в нужной группе или правилах маршрутизации.

Модель обновляется раз в **168 часов**. Ссылка всегда ведёт на последний стабильный релиз. Чтобы показывать группу в интерфейсе, замените `hidden: true` на `hidden: false`.
