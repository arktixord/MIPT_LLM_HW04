# HW4 evidence bundle (tracked, small)

Final artifacts and canonical logs for verification. Large working files and LoRA adapters stay
in ignored `outputs/` and on the rented server:

- DPO adapter (beta=0.1): `/root/llm_hw/hw04_dpo_grpo/outputs/dpo_adapter`
- DPO ablation adapter (beta=0.2): `/root/llm_hw/hw04_dpo_grpo/outputs/dpo_ablation_adapter`
- GRPO adapter: `/root/llm_hw/hw04_dpo_grpo/outputs/grpo_adapter`

Contents:
- `experiments.csv` — dev summary table (same as root `experiments.csv`)
- `metrics_base.json`, `metrics_dpo.json`, `metrics_grpo.json`, `metrics_dpo_ablation.json`
- `pair_stats.json` — DPO pair collection stats (400 generations, 56 pairs)
- `grpo_reward_history.jsonl` — 50 GRPO reward points (source of `reward_curve.png`)
- `error_analysis.md/.json`, `errors_final.jsonl`, `errors_summary.json` — selected 5 dev errors
  (3 misread-condition + 2 arithmetic = contrast) and reward-hack checks
- `report_stats.json` — all dev scores and McNemar comparisons
- `test_stats.json` — test files: 1319 ids, shares, field mismatches, sha256
- `ablation_traceability.txt` — final beta=0.2 adapter hash/timestamps and dev before→after
- `mean_answer_tokens_verification.txt` — server tokenizer recomputation matching experiments.csv
- `logs/` — canonical final logs (DPO lr=5e-5, ablation beta=0.2, GRPO, predictions, builds)
