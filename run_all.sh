#!/usr/bin/env bash
# Запуск всего цикла ДЗ 4. Пример: GPUS=0,1,2,3 PYTHON=python ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
GPUS="${GPUS:-0}"
PYTHON="${PYTHON:-python}"
exec "$PYTHON" pipeline.py --gpus "$GPUS" --python "$PYTHON" "$@"
