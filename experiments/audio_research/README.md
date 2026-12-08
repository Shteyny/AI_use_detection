# Исследовательское обучение аудио

Фактические результаты и ограничения: [RESULTS.md](RESULTS.md).
Это исследовательские CLI-скрипты; они не импортируются веб-приложением.
Не подключайте экспериментальную голову как стандартный TransferClassifier:
она использует подмножество признаков и отдельно подобранный порог.

Нужны Python 3.10, зависимости проекта для ML/данных, scikit-learn, joblib,
threadpoolctl и локальный WavLM Base Plus. Проверенные версии перечислены
в reports/runtime_versions.json. Для fine-tuning требуется CUDA.

Пример PowerShell (из корня репозитория, после подготовки исходных данных):

```powershell
$env:AI_USE_WAVLM_PATH='E:/AIUseRuntime/models/wavlm-base-plus'
$env:AI_USE_ASVSPOOF_CACHE='E:/AIUseRuntime/features/asvspoof-wavlm.npz'
python -B experiments/audio_research/train_available_audio.py
python -B experiments/audio_research/search_audio_models.py
python -B experiments/audio_research/extend_audio_search.py
python -B experiments/audio_research/finetune_audio.py
$env:AUDIO_RUN_NAME='finetune_augmented'
$env:AUDIO_TRAIN_LAYERS='6'
$env:AUDIO_ENCODER_LR='3e-6'
$env:AUDIO_HEAD_LR='1e-4'
$env:AUDIO_AUGMENT='1'
python -B experiments/audio_research/finetune_audio.py
$env:AUDIO_RUN_NAME='finetune_full'
$env:AUDIO_TRAIN_LAYERS='12'
python -B experiments/audio_research/finetune_audio.py
python -B experiments/audio_research/select_audio_experiment.py
```

Выход по умолчанию: reports/audio-research. Для повторного запуска используйте
новый пустой AI_USE_TRAINING_OUTPUT: начальная линейная модель защищена от
перезаписи. Другие этапы перезаписывают только файлы своего текущего эксперимента.
AI_USE_PROJECT_ROOT позволяет явно задать корень проекта.

Первый этап использует только уже подготовленные NPZ и metadata.json MLAAD-tiny;
он восстанавливает разметку по фиксированной исходной схеме и исключает отсутствующие
записи. Дополнительные записи не скачиваются. ASVspoof feature cache должен
соответствовать исходному манифесту и энкодеру. Не копируйте чужие кэши без проверки
происхождения. Финальная оценка предназначена для однократного запуска после
завершения всех вариантов; повторный подбор по результатам test запрещён методикой.

Проверка загрузчика:

```powershell
python -m pytest -q experiments/audio_research/test_experimental_head.py
```

Для инференса получите признаки штатным SpeechEncoder с прежней предобработкой
(моно, 16000 Гц, 2 секунды), затем передайте матрицу в ExperimentalHead.scores.
Метод predict применяет сохранённый порог; не заменяйте его на 0.5.
