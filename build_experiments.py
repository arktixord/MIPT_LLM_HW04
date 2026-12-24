#!/usr/bin/env python3
"""Aggregate HW4 dev metrics, McNemar comparisons and experiments.csv."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score as score_lib  # noqa: E402
from common import MODEL_ID, read_jsonl, write_json  # noqa: E402


def load_json_if_exists(path):
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def mean_answer_tokens(rows, tokenizer=None):
    if not rows:
        return 0.0
    if tokenizer is not None:
        counts = []
        for r in rows:
            ids = tokenizer(r.get("text", ""), add_special_tokens=False)["input_ids"]
            counts.append(len(ids))
    else:
        counts = [len(r.get("text", "").split()) for r in rows]
    return sum(counts) / len(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-ref", default="data/dev.jsonl")
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--out-csv", default="experiments.csv")
    ap.add_argument("--out-stats", default="outputs/report_stats.json")
    ap.add_argument("--base-pred", default="outputs/dev_answers_base.jsonl")
    ap.add_argument("--dpo-pred", default="outputs/dev_answers_dpo.jsonl")
    ap.add_argument("--grpo-pred", default="outputs/dev_answers_grpo.jsonl")
    ap.add_argument("--ablation-pred", default="outputs/dev_answers_dpo_ablation.jsonl")
    args = ap.parse_args()

    ref = read_jsonl(args.dev_ref)
    preds = {
        "base": (args.base_pred, "base"),
        "dpo": (args.dpo_pred, "dpo"),
        "grpo": (args.grpo_pred, "grpo"),
        "dpo_ablation": (args.ablation_pred, "dpo_ablation"),
    }
    rows_by_key = {}
    scores = {}
    for key, (path, _) in preds.items():
        p = Path(path)
        if not p.exists():
            print(f"WARNING: missing {p}; skipping {key}")
            continue
        rows = read_jsonl(p)
        rows_by_key[key] = rows
        res = score_lib.score(rows, ref)
        scores[key] = res
        print(f"{key}: accuracy={res['accuracy']:.4f} answer_share={res['answer_share']:.4f} n={res['n']}")

    tokenizer = None
    try:
        from common import load_tokenizer
        tokenizer = load_tokenizer(MODEL_ID)
    except Exception as exc:
        print(f"WARNING: tokenizer unavailable ({exc}); mean_answer_tokens uses whitespace words")

    out_dir = Path(args.outputs_dir)
    metrics = {
        "base": {"generations": 0, "train_minutes": 0.0, "method": "base", "name": "base"},
        "dpo": load_json_if_exists(out_dir / "metrics_dpo.json"),
        "grpo": load_json_if_exists(out_dir / "metrics_grpo.json"),
        "dpo_ablation": load_json_if_exists(out_dir / "metrics_dpo_ablation.json"),
    }
    pair_stats = load_json_if_exists(out_dir / "pair_stats.json")

    csv_rows = []
    for key, method_default in [("base", "base"), ("dpo", "dpo"), ("grpo", "grpo"),
                                ("dpo_ablation", "dpo_ablation")]:
        if key not in scores:
            continue
        m = metrics.get(key) or {}
        gen = m.get("generations", 0)
        if key == "dpo_ablation" and not gen:
            gen = (pair_stats or {}).get("total_generations", 0)
        if key == "dpo" and m and "generations" not in m:
            gen = (pair_stats or {}).get("total_generations", 0)
        csv_rows.append({
            "name": m.get("name", key),
            "method": m.get("method", method_default),
            "generations": int(gen),
            "train_minutes": round(float(m.get("train_minutes", 0.0)), 2),
            "dev_accuracy": round(float(scores[key]["accuracy"]), 4),
            "mean_answer_tokens": round(mean_answer_tokens(rows_by_key[key], tokenizer), 1),
        })

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["name", "method", "generations", "train_minutes",
                           "dev_accuracy", "mean_answer_tokens"]
        )
        writer.writeheader()
        for r in csv_rows:
            writer.writerow(r)
    print(f"Wrote {len(csv_rows)} rows to {args.out_csv}")

    comparisons = {}
    pairs_to_compare = [("dpo_vs_base", "dpo", "base"),
                        ("grpo_vs_base", "grpo", "base"),
                        ("dpo_vs_grpo", "dpo", "grpo"),
                        ("ablation_vs_dpo", "dpo_ablation", "dpo")]
    for label, new_key, base_key in pairs_to_compare:
        if new_key in scores and base_key in scores:
            c = score_lib.compare(scores[new_key], scores[base_key])
            comparisons[label] = {
                "only_new": c["only_new"],
                "only_base": c["only_base"],
                "delta": round(c["delta"], 6),
                "p_value": round(c["p_value"], 6),
            }

    stats = {
        "scores": {
            k: {
                "accuracy": round(scores[k]["accuracy"], 6),
                "answer_share": round(scores[k]["answer_share"], 6),
                "field_mismatch": scores[k]["field_mismatch"],
                "n": scores[k]["n"],
            } for k in scores
        },
        "comparisons": comparisons,
        "metrics": metrics,
        "pair_stats": pair_stats,
        "experiments_rows": csv_rows,
    }
    write_json(args.out_stats, stats)

    lines = [
        "| name | method | generations | train_minutes | dev_accuracy | mean_answer_tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in csv_rows:
        lines.append(
            f"| {r['name']} | {r['method']} | {r['generations']} | {r['train_minutes']:.1f} | "
            f"{r['dev_accuracy']:.4f} | {r['mean_answer_tokens']:.1f} |"
        )
    (out_dir / "experiments_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote stats to {args.out_stats}")


if __name__ == "__main__":
    main()
