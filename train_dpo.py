#!/usr/bin/env python3
"""Train a LoRA adapter with DPO on the collected preference pairs (HW4)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    ALL_TARGETS, MODEL_ID, build_config, build_messages, load_causal_lm, load_tokenizer,
    make_trainer, read_jsonl, write_json,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dpo")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--pairs-file", default="outputs/pairs.jsonl")
    ap.add_argument("--pair-stats", default="outputs/pair_stats.json")
    ap.add_argument("--generations", type=int, default=-1, help="generation budget used for pairs")
    ap.add_argument("--output-dir", default="outputs/dpo_adapter")
    ap.add_argument("--metrics-out", default="outputs/metrics_dpo.json")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--train-precision", default="fp32", choices=["fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pairs_path = Path(args.pairs_file)
    if not pairs_path.exists():
        sys.exit(f"Missing pairs file: {pairs_path}. Run generate_pairs.py first.")
    pairs = read_jsonl(args.pairs_file)
    if not pairs:
        sys.exit("Pairs file is empty.")
    generations = args.generations
    if generations < 0:
        stats_path = Path(args.pair_stats)
        if stats_path.exists():
            with open(stats_path, encoding="utf-8") as f:
                generations = int(json.load(f).get("total_generations", 0))
        else:
            generations = 0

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
    print(f"[{args.name}] trainable params: {trainable_params:,}, pairs: {len(pairs)}")

    data = []
    for p in pairs:
        data.append({
            "prompt": build_messages(p["question"]),
            "chosen": [{"role": "assistant", "content": p["chosen"]}],
            "rejected": [{"role": "assistant", "content": p["rejected"]}],
            "chat_template_kwargs": {"enable_thinking": False},
        })
    try:
        from datasets import Dataset
        train_dataset = Dataset.from_list(data)
    except Exception:
        train_dataset = data

    from trl import DPOConfig, DPOTrainer
    cfg_kwargs = dict(
        output_dir=str(Path(args.output_dir) / "trainer_tmp"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        beta=args.beta,
        max_length=args.max_length,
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
    )
    training_args = build_config(DPOConfig, **cfg_kwargs)
    trainer = make_trainer(
        DPOTrainer,
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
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
        "method": "dpo",
        "model_id": args.model_id,
        "beta": args.beta,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "rank": args.rank,
        "alpha": args.alpha,
        "num_pairs": len(pairs),
        "generations": generations,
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
