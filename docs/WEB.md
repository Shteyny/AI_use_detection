# AI Sentinel · локальный запуск

Из корня скопируйте .env.example в .env и задайте POSTGRES_PASSWORD случайной строкой из 32 или более букв и цифр. Выполните docker compose up --build и откройте http://localhost:8080. Dockerfile использует CPU. Данные PostgreSQL остаются в pgdata. Redis доступен через профиль queue, текущий исполнитель работает внутри API. Для остановки выполните docker compose down. Порт опубликован только на loopback. Не публикуйте сервис без авторизации, TLS и изоляции декодера.

## Без Docker

Используйте Python 3.10, Node 22 и npm. Из корня в активном окружении выполните

    python -m pip install -e ".[video,ml,advanced,dev,ui]" -r backend/requirements.txt
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

Для уже подготовленного окружения Windows можно задать $env:PYTHONPATH="src" и запустить .venv310/Scripts/python -m uvicorn backend.app.main:app. Во втором терминале

    cd frontend
    npm ci
    npm run dev

Откройте http://localhost:5173. При отсутствии npm в PATH в этой рабочей копии из frontend доступен node ../.tools/package/bin/npm-cli.js run dev. По умолчанию используется локальная sentinel.db. Для PostgreSQL задайте DATABASE_URL=postgresql+psycopg://user:password@host/db в окружении и установите psycopg из backend/requirements.txt. Таблицы создаются при запуске. Один процесс, без --workers. DEVICE принимает cpu, auto или cuda при совместимом Torch. REPORT_FONT задаёт путь к TTF с кириллицей.

## Веса

Файловый анализ и Live Monitor используют экспериментальную аудиоголову expanded_002 из experiments/audio_expansion/selected_head.npz. При первом запуске Docker Compose сервис encoder скачивает WavLM Base Plus (около 378 МБ) в том wavlm и проверяет SHA-256. При повторном запуске используется локальная копия. Для запуска без Docker выполните в окружении проекта:

    python scripts/prepare_wavlm.py

AI_USE_WAVLM_PATH позволяет выбрать каталог энкодера. В отчёте указаны имя модели, оценка TTS для каждого пригодного окна и порог из NPZ (0,8293496716). Модель предназначена для исследовательского использования, условия MLAAD описаны в experiments/audio_expansion/README.md. Для прежней аудиомодели установите AUDIO_MODEL=baseline в окружении процесса API и предоставьте checkpoints/audio-wavlm-baseline.json с указанными в нём файлами.

Для видео нужны checkpoints/video-efficientnet.json, соответствующие энкодер и голова и checkpoints/face_detection_yunet_2023mar.onnx. Пути в JSON должны быть доступны внутри контейнера. После замены весов перезапустите API.
При наличии лицензированных данных, манифеста и исходного энкодера можно обучить новую голову через scripts/train_transfer.py MANIFEST --kind audio --encoder PATH --cache CACHE --output checkpoints/audio-wavlm-baseline.json (для видео kind video и video-efficientnet.json). Это другая модель, для неё нужна своя оценка. Подготовка данных описана в DATA_SOURCES.md. Старые .pt остаются в Streamlit.

## API

OpenAPI и /docs доступны на порту 8000 при прямом запуске. Префикс /api/v1.

* GET /health проверяет БД. GET /models/status различает missing_checkpoint, invalid_bundle, unverified (файлы найдены), load_failed и loaded.
* POST /analyses?name=sample.wav принимает исходные байты, без multipart. Например curl --data-binary @sample.wav 'http://127.0.0.1:8000/api/v1/analyses?name=sample.wav'. Ответ 202 содержит id. Допустимы WAV, MP3, AAC, M4A, FLAC, OGG, MP4, MOV, MKV, WebM. До 256 МиБ и 600 с. Таймаут передачи 120 с.
* GET /analyses и GET /analyses/{id} возвращают метаданные. Статусы queued, running, completed, failed, interrupted, timeout. GET /analyses/{id}/result возвращает раздельные отчёты и предупреждения, до готовности 409. completed означает завершение хотя бы одного канала. LIVE означает отсутствие отмеченных интервалов среди пригодных. UNKNOWN означает отсутствие вывода.
* GET /analyses/{id}/report экспортирует JSON, ?format=pdf выдаёт краткую сводку. DELETE /analyses/{id} отменяет ожидание, удаляет метаданные и результаты. Файл очищается после выхода исполнителя.
* WS /live/{session_id} принимает текстовый JSON с offset (секунды от начала, строго возрастают), затем бинарный самостоятельный WebM до 16 МиБ. Дождитесь ответа перед следующей парой. offset и относительные времена внутри фрагмента позволяют восстановить время. Закрытие сокета завершает сессию. Требуются localhost или HTTPS и браузер с getDisplayMedia и MediaRecorder WebM.

## Проверки

    python -m pytest tests backend/tests
    cd frontend
    npm test
    npm run build

Для tests/test_sentinel.py нужны реальные примеры из demo/config.json в data/raw/demo. Для ручной проверки выберите вкладку со звуком, повторите без аудио, поставьте на паузу, остановите через системную панель и убедитесь, что индикатор захвата исчез. Сравните результаты с исходным демо на одних данных.
