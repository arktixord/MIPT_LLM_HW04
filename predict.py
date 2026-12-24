#!/usr/bin/env python3
"""Predict GSM8K-style answers for HW4.

Example:
    python predict.py --adapter outputs/grpo_adapter --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import MODEL_ID, load_inference_model, predict_rows, read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="HW4 greedy math prediction")
    ap.add_argument("--adapter", default="none", help="PEFT adapter path or id, or 'none' for base model")
    ap.add_argument("--input", default="data/test_inputs.jsonl")
    ap.add_argument("--output", default="test_answers.jsonl")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-prompt-length", type=int, default=512)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    if args.shard_count > 1:
        rows = rows[args.shard_index::args.shard_count]
    model, tokenizer, device = load_inference_model(args.adapter, args.model_id, args.dtype)
    preds = predict_rows(
        model, tokenizer, rows,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
        max_prompt_length=args.max_prompt_length,
    )
    write_jsonl(args.output, preds)
    print(f"Wrote {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
