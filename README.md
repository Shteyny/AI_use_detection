# AI Use Detection

Исследовательский прототип помощника модератора: обработка аудио/видео,
экспериментальные PyTorch-модели, обучение и Streamlit-интерфейс.
На текущей машине подготовлены данные и веса учебной демонстрации.
Запуск: двойной щелчок по launch_demo.bat. Подробности: DEMO_GUIDE.md.
При переносе проекта без исключённых из Git весов результат будет UNKNOWN.
Происхождение данных и обучение: DATA_SOURCES.md.
Статус этапов и результаты проверок: [plan.md](plan.md).

## Установка и запуск
Требуется Python 3.10. На этой машине .venv уже подготовлено.

    py -3.10 -m venv .venv
    .venv/Scripts/python -m pip install -e ".[video,ml,ui,dev]"
    .venv/Scripts/python -m streamlit run streamlit_app.py --server.address localhost

Откройте показанный локальный адрес. Выберите видео либо PCM WAV 8/16/32-bit.
24-bit и float WAV не поддерживаются. Для потока выберите «Камера и микрофон»,
нажмите START и разрешите доступ в браузере. Автоматического подключения
к Zoom/Teams нет. Удалённое размещение потребует HTTPS и ICE/TURN-конфигурации;
прототип рассчитан на локальный запуск.

Пути к обученным .pt указываются в боковой панели. Видео ограничено числом
кадров, загружаемое аудио — 120 секундами. Временные файлы удаляются после
обработки, поток не записывается. Аудио оценивается отдельно от лиц.

## Данные и обучение
JSON-манифест исходников — массив объектов, пути относительно манифеста:

    [{"path":"real.wav","label":0,"group":"person-001"},
     {"path":"cloned.wav","label":1,"group":"person-001"}]

Для audio: 0=LIVE, 1=TTS; для video: 0=LIVE, 1=DEEPFAKE.
Группа объединяет человека и производные исходной записи. Нужны минимум пять
независимых групп и оба класса в каждом split. Пример выше показывает формат,
а не готовый датасет. Убедитесь в корректности разметки и прав на данные.

    .venv/Scripts/python -m ai_use_detection.cli prepare data/raw/sources.json data/processed/audio --kind audio
    .venv/Scripts/python -m ai_use_detection.cli split data/processed/audio/manifest.json data/processed/audio/splits.json
    .venv/Scripts/python -m ai_use_detection.cli train data/processed/audio/splits.json checkpoints/audio.pt --kind audio --epochs 10
    .venv/Scripts/python -m ai_use_detection.cli evaluate data/processed/audio/splits.json checkpoints/audio.pt reports/audio-test.json

Для видео повторите с --kind video и отдельными каталогами.
Подготовка видео берёт непрерывные последовательности из 16 лиц RGB 96×96
в диапазоне [0,1], прерывая их при отсутствии или множественных лицах.
Используйте записи одного участника с меткой, относящейся к его лицу.
Аудио разбивается на полные окна по 2 секунды, 16 кГц; хвосты отбрасываются.
Видео обрабатывается в исходном темпе кадров; перенос между FPS требует исследования.

NPZ содержит faces либо audio и scalar sample_rate. Манифест содержит path,
label, group, после split также split=train/validation/test. Дубликаты массивов
и пересечения групп отвергаются. Это не заменяет аудит идентичностей человеком.
Если случайное разбиение не даёт оба класса в каждой части, подготовьте
проверенные назначения split вручную; валидация всё равно обязательна.

Варианты эксперимента: --loss focal и/или --weighted-sampler.
Каждый эксперимент сохраняйте в новый файл. Веса выбираются по validation loss.
Test не используется для выбора весов; подбор параметров по test нарушает
независимость оценки. Отчёт включает ошибки, хеши и метрики; неопределённые
значения представлены null. Тестовые веса из pytest не являются детекторами.

## Архитектура и ограничения
- audio: framing → periodic Hann → STFT → power → HTK mel → dB.
  Формат (time, mel), без центрирования; power делится на n_fft,
  mel-фильтры нормированы по площади.
- video: OpenCV → Haar → RGB crop → IoUTracker → окно → CNN+GRU.
- models/training: CPU baseline, единая предобработка, checkpoints, Grad-CAM.
- application: per-track EMA, triage, позднее объединение вероятностей.
- ui: Streamlit/WebRTC, потокобезопасные снимки состояния.

Вероятности не калиброваны. UNKNOWN не означает LIVE. Haar чувствителен
к ракурсам и качеству. Объединение допустимо лишь для одного установленного
субъекта; в интерфейсе такого соответствия аудио/видео нет. Обучаемая
мультимодальная модель и распознавание AI_ASSISTED не реализованы.
Поведение не доказывает использование AI; автоматической блокировки нет.

## Проверки
    .venv/Scripts/ruff check src tests streamlit_app.py
    .venv/Scripts/ruff format --check src tests streamlit_app.py
    .venv/Scripts/python -m pytest -v
    .venv/Scripts/python -m ai_use_detection.cli benchmark --iterations 100

146 тестов проходят с полными зависимостями. Без optional extras соответствующие
тесты пропускаются. Базовый benchmark синтетический; замеры обученных моделей: reports/trained-benchmark.json.
Цели качества пока не подтверждены. Физическая камера/микрофон и полное
соединение WebRTC требуют отдельной проверки. Данные, веса, отчёты, .env
и окружение исключены из Git.

Демонстрационные test-метрики и измеренные задержки приведены в DEMO_GUIDE.md.
Данные и веса уже находятся на этой машине; Git их не включает.

## AI Sentinel

[Веб-приложение, установка весов, Docker, API и тесты](docs/WEB.md) · [Аудит](docs/REPOSITORY_AUDIT.md) · [Ограничения](docs/KNOWN_LIMITATIONS.md)
