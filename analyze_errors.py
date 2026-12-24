#!/usr/bin/env python3
"""Select HW4 dev errors, inspect format/reward-hack indicators."""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score as score_lib  # noqa: E402
from common import extract_answer, read_jsonl, write_json  # noqa: E402

# Parsed wrong-number dev errors giving a clear misread-condition vs arithmetic contrast:
# d_0001/d_0002/d_0005 = misunderstood conditions (arithmetic steps themselves correct),
# d_0028/d_0044 = correct setup, wrong arithmetic (sum slip; 50% cut computed as /1.5).
DEFAULT_SELECT_IDS = ("d_0001", "d_0002", "d_0005", "d_0028", "d_0044")


def before_marker(text):
    if not isinstance(text, str):
        return ""
    idx = text.find("####")
    return text[:idx] if idx >= 0 else text


def short(s, limit=600):
    s = (s or "").replace("\n", " ")
    return s if len(s) <= limit else s[:limit] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-ref", default="data/dev.jsonl")
    ap.add_argument("--pred", default="outputs/dev_answers_grpo.jsonl")
    ap.add_argument("--out-md", default="outputs/error_analysis.md")
    ap.add_argument("--out-json", default="outputs/error_analysis.json")
    ap.add_argument("--select-ids", default=",".join(DEFAULT_SELECT_IDS),
                    help="comma-separated dev ids to feature; empty -> pick parsed wrong answers")
    args = ap.parse_args()

    ref_rows = read_jsonl(args.dev_ref)
    pred_rows = read_jsonl(args.pred)
    res = score_lib.score(pred_rows, ref_rows)
    ref_by_id = {r["id"]: r for r in ref_rows}
    pred_by_id = {}
    for r in pred_rows:
        pred_by_id.setdefault(r["id"], r)

    errors = []
    for r in ref_rows:
        rid = r["id"]
        if res["correct"].get(rid, False):
            continue
        p = pred_by_id.get(rid) or {}
        text = p.get("text", "")
        got = extract_answer(text)
        errors.append({
            "id": rid,
            "question": r["question"],
            "expected": r["answer"],
            "got": got,
            "answer_field": p.get("answer"),
            "reason": "нет ответа" if got is None else "неверное число",
            "text": text,
        })

    # Prefer errors with a parsed but wrong number: missing answers are usually truncations.
    # Default ids were inspected to give a clear misread-condition vs arithmetic-mistake contrast.
    with_answer = [e for e in errors if e["got"] is not None]
    without = [e for e in errors if e["got"] is None]
    by_id_err = {e["id"]: e for e in errors}
    selected = []
    wanted = [x.strip() for x in args.select_ids.split(",") if x.strip()]
    for rid in wanted:
        if rid in by_id_err and by_id_err[rid] not in selected:
            selected.append(by_id_err[rid])
    for pool in (with_answer, without):
        for e in pool:
            if len(selected) >= 5:
                break
            if e not in selected:
                selected.append(e)
        if len(selected) >= 5:
            break
    selected = selected[:5]

    # Reward hacking checks.
    hack_like = []
    prefix_lengths = []
    for p in pred_rows:
        text = p.get("text", "") or ""
        prefix = before_marker(text).strip()
        if extract_answer(text) is not None:
            prefix_lengths.append(len(prefix))
            if len(prefix) < 20:
                hack_like.append({"id": p["id"], "text": text, "reason": "almost no reasoning before ####"})
    mean_prefix = sum(prefix_lengths) / len(prefix_lengths) if prefix_lengths else 0.0

    lines = [
        f"Prediction file: `{args.pred}`; dev accuracy: {res['accuracy']:.4f} "
        f"({sum(res['correct'].values())}/{res['n']}), answer share: {res['answer_share']:.4f}",
        "",
        "| # | id | expected | got | reason | question (short) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for i, e in enumerate(selected, 1):
        lines.append(
            f"| {i} | {e['id']} | {e['expected']} | {e['got']} | {e['reason']} | "
            f"{short(e['question'], 220)} |"
        )
    lines.append("")
    for i, e in enumerate(selected, 1):
        lines.append(f"### Error {i} ({e['id']})")
        lines.append(f"Question: {e['question']}")
        lines.append(f"Expected: {e['expected']}; got: {e['got']}")
        lines.append(f"Answer: {short(e['text'], 700)}")
        lines.append("")
    lines.append("## Reward-hack check")
    lines.append(
        f"Rows with parsed answer: {len(prefix_lengths)}; mean reasoning chars before ####: "
        f"{mean_prefix:.1f}; answers with <20 reasoning chars: {len(hack_like)}"
    )
    for h in hack_like[:5]:
        lines.append(f"- {h['id']}: {short(h['text'], 200)}")

    md = "\n".join(lines)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    write_json(args.out_json, {
        "accuracy": res["accuracy"],
        "answer_share": res["answer_share"],
        "total_errors": len(errors),
        "selected": selected,
        "reward_hack": {
            "rows_with_answer": len(prefix_lengths),
            "mean_reasoning_chars_before_marker": mean_prefix,
            "short_reasoning_examples": hack_like[:20],
            "short_reasoning_count": len(hack_like),
        },
    })
    print(md[:4000])
    print(f"\nSaved {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
