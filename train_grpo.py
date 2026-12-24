#!/usr/bin/env python3
"""Train a LoRA adapter with GRPO on GSM8K-style train tasks (HW4)."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    ALL_TARGETS, MODEL_ID, build_config, build_messages, load_causal_lm, load_tokenizer,
    make_reward_func, make_trainer, read_jsonl, select_tasks, write_json, write_jsonl,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="grpo")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--train-file", default="data/train.jsonl")
    ap.add_argument("--num-tasks", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="outputs/grpo_adapter")
    ap.add_argument("--metrics-out", default="outputs/metrics_grpo.json")
    ap.add_argument("--reward-history", default="outputs/grpo_reward_history.jsonl")
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2,
                    help="per_device_train_batch_size (completions per forward)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="default: ceil(num_tasks * num_generations / batch_size)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--format-bonus", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--train-precision", default="fp32", choices=["fp16", "fp32"])
    args = ap.parse_args()

    train_rows = read_jsonl(args.train_file)
    tasks = select_tasks(train_rows, args.num_tasks, args.seed)
    steps = args.max_steps
    if steps <= 0:
        effective_batch = max(1, args.batch_size * args.grad_accum)
        steps = math.ceil(len(tasks) * args.num_generations / effective_batch)
    generations = steps * args.batch_size * args.grad_accum

    torch = __import__("torch")
    tokenizer = load_tokenizer(args.model_id)
    model = load_causal_lm(args.model_id, dtype=torch.float32)
    if torch.cuda.is_available():
        model.to("cuda")

    from peft import LoraConfig, get_peft_model
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(ALL_TARGETS),
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.name}] tasks={len(tasks)}, steps={steps}, generations={generations}, "
          f"trainable_params={trainable_params:,}")

    data = []
    for t in tasks:
        data.append({
            "prompt": build_messages(t["question"]),
            "answer": str(t["answer"]),
        })
    try:
        from datasets import Dataset
        train_dataset = Dataset.from_list(data)
    except Exception:
        train_dataset = data

    reward_fn = make_reward_func(format_bonus=args.format_bonus)

    history_path = Path(args.reward_history)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    if history_path.exists():
        history_path.unlink()

    from transformers import TrainerCallback

    class RewardHistoryCallback(TrainerCallback):
        def __init__(self):
            self.last_step = None

        def on_log(self, args_, state, control, logs=None, **kwargs):
            if not logs:
                return
            keys = [k for k in logs if "reward" in k.lower()]
            key = None
            if "reward" in logs:
                key = "reward"
            else:
                for k in keys:
                    if k.endswith("/mean"):
                        key = k
                        break
                if key is None and keys:
                    key = keys[0]
            if key is None:
                return
            try:
                value = float(logs[key])
            except (TypeError, ValueError):
                return
            step = int(getattr(state, "global_step", 0))
            row = {"step": step, "reward": value, "key": key}
            with open(history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            self.last_step = step

    from trl import GRPOConfig, GRPOTrainer
    cfg_kwargs = dict(
        output_dir=str(Path(args.output_dir) / "trainer_tmp"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=steps,
        learning_rate=args.lr,
        beta=args.beta,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        steps_per_generation=args.grad_accum,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        fp16=bool(torch.cuda.is_available() and args.train_precision == "fp16"),
        bf16=False,
        optim="adamw_torch",
        remove_unused_columns=False,
        gradient_checkpointing=False,
        seed=args.seed,
        data_seed=args.seed,
        shuffle_dataset=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    training_args = build_config(GRPOConfig, **cfg_kwargs)
    trainer = make_trainer(
        GRPOTrainer,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        reward_funcs=[reward_fn],
        tokenizer=tokenizer,
        callbacks=[RewardHistoryCallback()],
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    train_minutes = (time.time() - t0) / 60.0
    peak_memory_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    metrics = {
        "name": args.name,
        "method": "grpo",
        "model_id": args.model_id,
        "num_tasks": len(tasks),
        "steps": steps,
        "num_generations": args.num_generations,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "generations": generations,
        "learning_rate": args.lr,
        "beta": args.beta,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_completion_length": args.max_completion_length,
        "format_bonus": args.format_bonus,
        "rank": args.rank,
        "alpha": args.alpha,
        "trainable_params": trainable_params,
        "train_minutes": round(train_minutes, 4),
        "peak_memory_gb": round(peak_memory_gb, 4),
        "adapter_dir": args.output_dir,
    }
    write_json(args.metrics_out, metrics)
    print(f"[{args.name}] done in {train_minutes:.2f} min, peak {peak_memory_gb:.2f} GB "
          f"-> {args.output_dir}, {args.metrics_out}")


if __name__ == "__main__":
    main()
