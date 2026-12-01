# Данные демонстрации

## Аудио

ASVspoof 2019 Logical Access, организаторы ASVspoof 2019.
Источник: https://zenodo.org/records/6906306
Зеркало: https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA
Фиксированная ревизия: aea92dd83a9c56e070c0b1e9f02e7c0d96216a4c.
Лицензия ODC-By 1.0; оригинальные LICENSE_text.txt и README.txt сохранены
в data/raw/asvspoof-demo. Ссылка на лицензию: https://opendatacommons.org/licenses/by/1-0/

Подвыборка: 2000 train (1000/1000), 400 validation (200/200),
600 test (73 bonafide / 527 spoof). Идентификаторы говорящих не пересекаются.
Test содержит новые для обучения системы синтеза. Метрики относятся только
к этой подвыборке, а не всему официальному ASVspoof benchmark.
Два секунды из центра каждой записи; короткие записи дополнены нулями.
Класс spoof включает синтез и конверсию голоса; в интерфейсе объединён в TTS.

Ссылка для цитирования: M. Todisco et al., ASVspoof 2019: Future Horizons
in Spoofed and Fake Audio Detection, Interspeech 2019.

## Видео

DeepfakeTIMIT, P. Korshunov and S. Marcel, Idiap.
Источник: https://zenodo.org/records/4068245 (CC BY-NC-ND 4.0).
Архив проверен по опубликованному MD5: 79b5dcee896ab825db43f1dfbdc8fdb5.
Оригиналы VidTIMIT, C. Sanderson:
https://conradsanderson.id.au/vidtimit/ и https://zenodo.org/records/158963.
Исходное уведомление VidTIMIT сохранено в data/raw/vidtimit/ORIGINAL_NOTICE.txt.
Это локальная исследовательская демонстрация; исходники не включены в Git.

Выбрано 8 пар замены лица, 16 людей, seed 42. Люди внутри пары всегда
относятся к одному split. Получено 624 окна по 16 кадров:
318 train, 160 validation, 146 test, оба класса поровну в каждой части.
Использован вариант higher_quality. Для каждого предложения взяты два окна,
а исходная геометрия обрезки лица одинакова у оригинала и подделки.
Клипы без однозначно найденного лица отбрасываются симметрично для обоих классов.
Сжатие и условия съёмки этого старого корпуса отличаются от конференций;
высокие результаты на нём не подтверждают перенос на современные deepfake.

Для цитирования:
- P. Korshunov and S. Marcel, DeepFakes: a New Threat to Face Recognition?
  Assessment and Detection, 2019.
- C. Sanderson and B.C. Lovell, Multi-Region Probabilistic Histograms for
  Robust and Scalable Identity Inference, LNCS 5558, pp. 199–208, 2009.

## Воспроизведение

Установить зависимости: .venv/Scripts/python -m pip install -e ".[video,ml,ui,dev,data]"

Загрузка аудио: .venv/Scripts/python scripts/download_audio_demo.py

Видео: скачать DeepfakeTIMIT.tar.gz по официальной ссылке выше в data/raw;
затем .venv/Scripts/python scripts/prepare_video_demo.py.
Скрипт загружает оригиналы VidTIMIT последовательно согласно просьбе автора.
Полные манифесты и provenance.json находятся в data/processed/*-demo.
Содержимое NPZ проверяется на точные дубликаты; визуально/акустически похожие
записи всё равно требуют отдельного аудита, один хеш его не заменяет.

Обучение аудио:

    .venv/Scripts/python -m ai_use_detection.cli train data/processed/asvspoof-demo/splits.json checkpoints/audio-demo-long.pt --kind audio --epochs 60 --batch-size 32 --cache-features --cpu-threads 4

Обучение видео:

    .venv/Scripts/python -m ai_use_detection.cli train data/processed/deepfaketimit-demo/splits.json checkpoints/video-demo-spatial.pt --kind video --epochs 80 --batch-size 8 --cache-features --cpu-threads 4

Для повторного эксперимента выбрать новый путь: имеющиеся веса не перезаписываются.
Выбор весов — по минимальному validation loss. Test не участвует в подборе.
Пакеты более одного примера требуют одинаковых размеров входов; подготовленные
демоданные удовлетворяют этому условию. Кэш работает только в памяти процесса.

Финальные отчёты: reports/audio-test.json, reports/video-test.json.
После обучения и оценки: .venv/Scripts/python scripts/build_demo.py.
Измерение задержек: .venv/Scripts/python scripts/benchmark_trained.py.
Примеры в каталоге выбираются детерминированно, без отбора по правильности ответа.
