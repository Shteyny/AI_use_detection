# Аудит AI Sentinel

Актуальную конфигурацию задают CURRENT_STATUS.md и demo/config.json. Метрики DEMO_GUIDE.md относятся к предыдущей версии. README, plan и DATA_SOURCES описывают также обучение старых .pt через cli и scripts. В src/ai_use_detection находятся доменные метки, порты, DSP, модели, подготовка данных, обучение, evaluation, tracking, application и UI. streamlit_app.py вызывает ui.app.main, ui.streaming обрабатывает WebRTC через LiveAudioProcessor и LiveVideoProcessor. scripts/launch_demo.py и launch_demo.bat остаются отдельным запуском.

ui.app.load_classifier выбирает TorchAudioClassifier/TorchVideoClassifier для .pt или models.transfer.TransferClassifier для текущих JSON v1. Последний открывает encoder_path и head_path относительно JSON. В checkpoints есть только .gitkeep. Примеры demo/config.json не поставляются. .runtime.json ссылается на отсутствующее окружение E:.

* audio.media.read_media_audio декодирует PyAV в mono float32 16 кГц. application.audio_analysis.analyze_audio берёт 32000 отсчётов без перекрытия, отбрасывает хвост, проверяет тишину, клиппинг и при наличии WebRTC VAD речь. WavLM объединяет средние и стандартные отклонения скрытых слоёв.
* VideoPipeline получает BGR кадры, YuNet и IoUTracker ведут до 8 лиц. prepare_face добавляет 10% поля, RGB 96×96 в [0,1]. Окно 16, шаг 8, сброс при пропуске, сглаживание 0.4. EfficientNet-B0 выбирает 4 кадра, масштабирует до 224 и нормирует по ImageNet.
* После стандартизации признаков линейная голова применяет sigmoid, порог 0.5. DetectionResult.confidence относится к выбранному классу. Между прогнозами трек хранит последнее решение. application.reporting формирует окна, интервалы и покрытие. UNKNOWN не содержит измеренной оценки.

pyproject требует Python 3.10, numpy >=1.24,<2, torch >=2.6,<3, torchvision >=0.21,<1, transformers >=4.49,<5, OpenCV headless >=4.8,<4.12. requirements.txt содержит лишь NumPy и pytest. Для API отдельно нужен av. tests покрывают DSP, IoU, NMS, обучение, модели, качество, отчёты, UI и видео. Тесты с опциональными библиотеками могут пропускаться.

Отдельного LICENSE в Git нет. DATA_SOURCES указывает ODC-By 1.0 для аудиоданных и источник DeepfakeTIMIT (Idiap). Права на распространение видео, энкодеров, YuNet, обученных голов и кода не подтверждены. До публикации проверить условия каждого артефакта.
