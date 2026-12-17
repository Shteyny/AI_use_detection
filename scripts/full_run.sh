#!/bin/bash
# macOS: view progress or resume after an interruption.
set -eu
cd "$(dirname "$0")/.."
data=data/processed/full
out=checkpoints/temporal
mkdir -p "$data"
running() {
    local pid
    pid=$(cat "$data/$1.pid" 2>/dev/null) || return 1
    [[ "$pid" =~ ^[0-9]+$ ]] && ps -p "$pid" -o command= | grep -Fq -- "-m scripts.$2"
}
start() {
    if running "$1" "$2"; then return; fi
    nohup caffeinate -i .venv/bin/python -u -m "scripts.$2" >> "$data/$1.log" 2>&1 < /dev/null &
    echo "$!" > "$data/$1.pid"
}
count=$(find "$data" -type f -name '*.npy' | wc -l | tr -d ' ')
case "${1:-status}" in
    resume)
        if [[ -s "$out/summary.json" ]]; then
            echo "Проверка уже завершена."
        else
            if (( count < 6000 )); then start prepare full_data; fi
            until [[ -s "$data/manifest.json" ]]; do
                running prepare full_data || { tail "$data/prepare.log"; exit 1; }
                sleep 2
            done
            start train train_full
        fi ;;
    status) ;;
    *) echo "bash scripts/full_run.sh [status|resume]"; exit 2 ;;
esac
echo "Обработано видео: $count / 6000"
if running prepare full_data; then echo "Загрузка и выделение лиц идут."; fi
if running train train_full; then
    if (( count < 6000 )); then echo "Обучение ждёт данные."; else echo "Обучение или проверка идёт."; fi
elif [[ ! -s "$out/summary.json" ]]; then
    echo "Обучение остановлено. См. $data/train.log"
fi
if [[ -f "$data/train.log" ]]; then tail -n 2 "$data/train.log"; fi
if [[ -s "$out/summary.json" ]]; then echo "Готово. Итоги в $out/summary.json"; fi
