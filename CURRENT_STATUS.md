# Состояние на момент остановки

Рабочая GPU-сборка: launch_demo.bat → http://127.0.0.1:8501.
Runtime: E:/AIUseRuntime/training, NVIDIA RTX 4060.
Аудио: WavLM + обученный классификатор, checkpoints/audio-wavlm-baseline.json.
ASVspoof test n=600: Recall 0.9051, Specificity 1.0, F1 0.9502.
Видео: EfficientNet + обученный классификатор, checkpoints/video-efficientnet.json.
Новые тестовые пары DeepfakeTIMIT n=320: Recall 0.98125, Specificity 0.99375, F1 0.98742.
Добавлены YuNet, контроль качества аудио и подробные русские отчёты.
Метрики относятся к указанным корпусам, не ко всем подделкам.

По просьбе пользователя работа остановлена немедленно. Загрузка MLAAD-tiny
не завершена; современные генераторы не участвовали в финальном обучении.
Русский независимый аудиотест не завершён; его результаты не заявляются.
Файлы незавершённых экспериментов сохранены для продолжения.
Актуальные отчёты: reports/audio-wavlm-baseline-test.json,
reports/video-efficientnet-test.json. Старые документы DEMO_GUIDE.md
содержат результаты предыдущей версии — использовать этот статус для новых метрик.
