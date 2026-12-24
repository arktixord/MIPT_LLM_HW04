# ДЗ 4. DPO и GRPO: дообучение с верифицируемой наградой

- **ФИО:** `Кобук Михаил Геннадьевич`
- **Группа:** `М05-604г`
- **Адаптер DPO:** `https://huggingface.co/arktixord/qwen3.5-0.8b-gsm8k-dpo`
- **Адаптер GRPO:** `https://huggingface.co/arktixord/qwen3.5-0.8b-gsm8k-grpo`

- **Адаптер DPO (абл.):** `https://huggingface.co/arktixord/qwen3.5-0.8b-gsm8k-dpo-beta02`

Модель: `Qwen/Qwen3.5-0.8B` (обучаются только LoRA-адаптеры через `DPOTrainer` и `GRPOTrainer` из TRL; ранг 16, alpha 32, целевые модули — все attention/linear-attention и MLP проекции).
Данные: `data/train.jsonl`, `data/dev.jsonl`, `data/test_inputs.jsonl` из материалов курса
(в репозиторий не коммитятся).

Промпт для всех моделей (база, DPO, GRPO, абляция) одинаковый: короткое решение в plain text,
последняя строка `#### <number>`. На T4 обучение идёт в fp32 (`--train-precision fp32`), а слой
Gated DeltaNet считается референсной torch-реализацией (`common.py` отключает hub/FLA-ядра):
их backward на T4 даёт NaN-градиенты и out-of-shared-memory.

## Данные

```bash
git clone --depth 1 --branch mipt_26f https://github.com/Dustin-RS/LLM_MIPT.git /tmp/LLM_MIPT
cp -r /tmp/LLM_MIPT/homeworks/hw04_dpo_grpo/data ./data
```

## Окружение

В Colab с T4 (torch 2.14.1 уже установлен; не переустанавливаем его из requirements):

```bash
pip install -r requirements.txt
```

## Шаги

1. Сбор пар для DPO (100 задач × 4 решения = 400 генераций базовой моделью):

```bash
python generate_pairs.py --num-tasks 100 --num-solutions 4 \
  --pairs-out outputs/pairs.jsonl --raw-out outputs/pairs_raw.jsonl \
  --stats-out outputs/pair_stats.json --tasks-out outputs/selected_tasks.jsonl
```

2. Обучение DPO (основной запуск, β=0.1, и абляция β=0.2 на тех же парах;
   `batch-size 1` × `grad-accum 4` = эффективный батч 4 пары, `max-length 384`,
   2 эпохи, lr 5e-5, fp32):

```bash
python train_dpo.py --name dpo --beta 0.1 --pairs-file outputs/pairs.jsonl \
  --pair-stats outputs/pair_stats.json \
  --output-dir outputs/dpo_adapter --metrics-out outputs/metrics_dpo.json

python train_dpo.py --name dpo_ablation --beta 0.2 --pairs-file outputs/pairs.jsonl \
  --pair-stats outputs/pair_stats.json \
  --output-dir outputs/dpo_ablation_adapter \
  --metrics-out outputs/metrics_dpo_ablation.json
```

3. Обучение GRPO с равным бюджетом генераций (100 задач × 4 решения, 50 шагов по
   8 решений = 2 задачи × 4, эффективный батч 8 решений через `batch-size 2` ×
   `grad-accum 4`, lr 5e-5, β=0, temperature 1.0, ≤256 токенов ответа, format bonus 0.1):

```bash
python train_grpo.py --name grpo --num-tasks 100 --num-generations 4 \
  --batch-size 2 --grad-accum 4 \
  --output-dir outputs/grpo_adapter --metrics-out outputs/metrics_grpo.json \
  --reward-history outputs/grpo_reward_history.jsonl
```

4. Ответы на dev и тест (жадная генерация, ≤256 новых токенов, одинаковый промпт и
   настройки, ранняя остановка после `#### <число>`):

```bash
python predict.py --adapter none --input data/dev.jsonl --output outputs/dev_answers_base.jsonl
python predict.py --adapter outputs/dpo_adapter --input data/dev.jsonl --output outputs/dev_answers_dpo.jsonl
python predict.py --adapter outputs/grpo_adapter --input data/dev.jsonl --output outputs/dev_answers_grpo.jsonl
python predict.py --adapter outputs/dpo_ablation_adapter --input data/dev.jsonl --output outputs/dev_answers_dpo_ablation.jsonl

python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter outputs/dpo_adapter --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter outputs/grpo_adapter --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

5. Метрики, таблица экспериментов, кривая награды и разбор ошибок:

```bash
python build_experiments.py
python plot_curve.py
python analyze_errors.py --pred outputs/dev_answers_grpo.jsonl
```

Весь цикл на двух GPU одной командой (в нашем прогоне на общем сервере использовались
изолированные карты `--gpus 2,3`):

```bash
python pipeline.py --gpus 0,1 --python python3
```

Метрика на dev:

```bash
python score.py --pred outputs/dev_answers_grpo.jsonl --ref data/dev.jsonl \
  --base outputs/dev_answers_base.jsonl
```

## Файлы

- `generate_pairs.py` — генерация решений базовой моделью и сбор пар для DPO.
- `train_dpo.py`, `train_grpo.py` — обучение LoRA-адаптеров через TRL.
- `predict.py` — генерация ответов базой или адаптером.
- `common.py` — промпт, загрузка модели, генерация, награда `math_reward`.
- `pipeline.py` — параллельный DAG-запуск всех шагов.
- `build_experiments.py`, `plot_curve.py`, `analyze_errors.py` — метрики, кривая, ошибки.
- `test_answers_base.jsonl`, `test_answers_dpo.jsonl`, `test_answers_grpo.jsonl`.
- `experiments.csv`, `reward_curve.png`, `report.md`.
- `results/` — компактные артефакты для проверки: метрики, `pair_stats.json`,
  `grpo_reward_history.jsonl`, `error_analysis.md/.json`, `errors_final.jsonl`,
  `report_stats.json`, `test_stats.json`, `ablation_traceability.txt` и канонические логи
  финальных запусков в `results/logs/`. Обученные LoRA-адаптеры в репозиторий не входят.
