#!/usr/bin/env python3
"""Generate base-model solutions for train tasks and collect DPO preference pairs (HW4)."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    MODEL_ID, apply_chat_template, build_messages, generate_texts, is_correct,
    load_inference_model, read_jsonl, select_tasks, write_json, write_jsonl,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--train-file", default="data/train.jsonl")
    ap.add_argument("--num-tasks", type=int, default=100)
    ap.add_argument("--num-solutions", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--pairs-out", default="outputs/pairs.jsonl")
    ap.add_argument("--raw-out", default="outputs/pairs_raw.jsonl")
    ap.add_argument("--stats-out", default="outputs/pair_stats.json")
    ap.add_argument("--tasks-out", default="outputs/selected_tasks.jsonl")
    args = ap.parse_args()

    train_rows = read_jsonl(args.train_file)
    tasks = select_tasks(train_rows, args.num_tasks, args.seed)
    selected_out = [
        {"id": r["id"], "question": r["question"], "answer": r["answer"]} for r in tasks
    ]
    write_jsonl(args.tasks_out, selected_out)
    print(f"Selected {len(tasks)} tasks (seed={args.seed})")

    model, tokenizer, device = load_inference_model("none", args.model_id, args.dtype)
    prompts = []
    for task in tasks:
        prompt = apply_chat_template(
            tokenizer, build_messages(task["question"]), add_generation_prompt=True
        )
        prompts.extend([prompt] * args.num_solutions)

    t0 = time.time()
    texts = generate_texts(
        model, tokenizer, prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        device=device,
        stop_on_answer=True,
        seed=args.seed,
    )
    gen_minutes = (time.time() - t0) / 60.0
    print(f"Generated {len(texts)} solutions in {gen_minutes:.2f} min")

    raw_rows = []
    pairs = []
    counts = {"all_correct": 0, "all_wrong": 0, "mixed": 0}
    for ti, task in enumerate(tasks):
        start = ti * args.num_solutions
        gen_texts = texts[start:start + args.num_solutions]
        flags = [is_correct(t, task["answer"]) for t in gen_texts]
        raw_rows.append({
            "id": task["id"],
            "question": task["question"],
            "answer": task["answer"],
            "generations": [{"text": t, "correct": bool(ok)} for t, ok in zip(gen_texts, flags)],
        })
        correct = [t for t, ok in zip(gen_texts, flags) if ok]
        wrong = [t for t, ok in zip(gen_texts, flags) if not ok]
        if correct and wrong:
            counts["mixed"] += 1
            pairs.append({
                "id": task["id"],
                "question": task["question"],
                "answer": task["answer"],
                "chosen": correct[0],
                "rejected": wrong[0],
            })
        elif correct:
            counts["all_correct"] += 1
        else:
            counts["all_wrong"] += 1

    write_jsonl(args.raw_out, raw_rows)
    write_jsonl(args.pairs_out, pairs)
    stats = {
        "num_tasks": len(tasks),
        "num_solutions": args.num_solutions,
        "total_generations": len(tasks) * args.num_solutions,
        "num_pairs": len(pairs),
        "pair_rate": round(len(pairs) / max(1, len(tasks)), 4),
        "counts": counts,
        "generation_minutes": round(gen_minutes, 4),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }
    write_json(args.stats_out, stats)
    print(f"Pairs: {len(pairs)} ({counts}) -> {args.pairs_out}")
    print(f"Stats -> {args.stats_out}")

    if not pairs:
        sys.exit("No DPO pairs were collected (all solutions wrong/correct). Increase --num-tasks.")


if __name__ == "__main__":
    main()
