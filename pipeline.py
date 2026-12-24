#!/usr/bin/env python3
"""DAG-scheduled end-to-end pipeline for HW4 on 1..N GPUs.

Dependencies are respected (DPO after pair collection, test predictions after
training), while independent jobs run in parallel on separate GPUs.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=os.environ.get("GPUS", "0"))
    ap.add_argument("--python", default=os.environ.get("PYTHON", sys.executable))
    ap.add_argument("--num-tasks", type=int, default=100)
    ap.add_argument("--num-solutions", type=int, default=4)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--grpo-batch-size", type=int, default=2)
    ap.add_argument("--grpo-grad-accum", type=int, default=4)
    ap.add_argument("--grpo-steps", type=int, default=-1)
    ap.add_argument("--ablation-beta", type=float, default=0.2)
    ap.add_argument("--dpo-beta", type=float, default=0.1)
    ap.add_argument("--skip-prefetch", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not (SCRIPT_DIR / "data" / "train.jsonl").exists():
        sys.exit(f"Missing {SCRIPT_DIR / 'data' / 'train.jsonl'}. Put the course data in ./data first.")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    python = args.python
    logs_dir = SCRIPT_DIR / "outputs" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (SCRIPT_DIR / "outputs").mkdir(exist_ok=True)

    grpo_steps_args = ["--max-steps", str(args.grpo_steps)] if args.grpo_steps > 0 else []

    # name, command after python, deps, priority (higher starts earlier), duration hint
    tasks = [
        ("base_dev", ["predict.py", "--adapter", "none", "--input", "data/dev.jsonl",
                      "--output", "outputs/dev_answers_base.jsonl"], [], 3, "base dev"),
        ("base_test", ["predict.py", "--adapter", "none", "--input", "data/test_inputs.jsonl",
                       "--output", "test_answers_base.jsonl"], [], 5, "base test"),
        ("pairs", ["generate_pairs.py", "--num-tasks", str(args.num_tasks),
                   "--num-solutions", str(args.num_solutions),
                   "--pairs-out", "outputs/pairs.jsonl",
                   "--stats-out", "outputs/pair_stats.json",
                   "--tasks-out", "outputs/selected_tasks.jsonl"], [], 6, "pair collection"),
        ("grpo_train", ["train_grpo.py", "--name", "grpo", "--num-tasks", str(args.num_tasks),
                        "--num-generations", str(args.num_generations),
                        "--batch-size", str(args.grpo_batch_size),
                        "--grad-accum", str(args.grpo_grad_accum),
                        "--output-dir", "outputs/grpo_adapter",
                        "--metrics-out", "outputs/metrics_grpo.json",
                        "--reward-history", "outputs/grpo_reward_history.jsonl"] + grpo_steps_args,
         [], 10, "GRPO training"),
        ("dpo_train", ["train_dpo.py", "--name", "dpo", "--beta", str(args.dpo_beta),
                       "--pairs-file", "outputs/pairs.jsonl",
                       "--pair-stats", "outputs/pair_stats.json",
                       "--output-dir", "outputs/dpo_adapter",
                       "--metrics-out", "outputs/metrics_dpo.json"], ["pairs"], 8, "DPO training"),
        ("dpo_ablation", ["train_dpo.py", "--name", "dpo_ablation",
                          "--beta", str(args.ablation_beta),
                          "--pairs-file", "outputs/pairs.jsonl",
                          "--pair-stats", "outputs/pair_stats.json",
                          "--output-dir", "outputs/dpo_ablation_adapter",
                          "--metrics-out", "outputs/metrics_dpo_ablation.json"], ["pairs"], 7,
         "DPO beta ablation"),
        ("dpo_dev", ["predict.py", "--adapter", "outputs/dpo_adapter", "--input", "data/dev.jsonl",
                     "--output", "outputs/dev_answers_dpo.jsonl"], ["dpo_train"], 5, "DPO dev"),
        ("dpo_test", ["predict.py", "--adapter", "outputs/dpo_adapter",
                      "--input", "data/test_inputs.jsonl",
                      "--output", "test_answers_dpo.jsonl"], ["dpo_train"], 8, "DPO test"),
        ("ablation_dev", ["predict.py", "--adapter", "outputs/dpo_ablation_adapter",
                          "--input", "data/dev.jsonl",
                          "--output", "outputs/dev_answers_dpo_ablation.jsonl"],
         ["dpo_ablation"], 4, "ablation dev"),
        ("grpo_dev", ["predict.py", "--adapter", "outputs/grpo_adapter", "--input", "data/dev.jsonl",
                      "--output", "outputs/dev_answers_grpo.jsonl"], ["grpo_train"], 6, "GRPO dev"),
        ("grpo_test", ["predict.py", "--adapter", "outputs/grpo_adapter",
                       "--input", "data/test_inputs.jsonl",
                       "--output", "test_answers_grpo.jsonl"], ["grpo_train"], 9, "GRPO test"),
    ]

    if args.dry_run:
        for name, cmd, deps, prio, desc in tasks:
            print(f"[dry-run] {name} (deps={deps}, prio={prio}): {python} {' '.join(cmd)}")
        print("[dry-run] build_experiments, plot_curve, analyze_errors")
        return

    def run_cpu(name, cmd):
        log_path = logs_dir / f"{name}.log"
        print(f"[cpu]   {name}", flush=True)
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.run([python] + cmd, cwd=str(SCRIPT_DIR),
                                  env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                  stdout=log_f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"{name} failed (exit {proc.returncode}); log: {log_path}\n{tail}")

    # Prefetch model/tokenizer once to avoid concurrent downloads by parallel workers.
    if not args.skip_prefetch:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[0]), "PYTHONUNBUFFERED": "1"}
        log_path = logs_dir / "warmup.log"
        print("[warmup] loading model, tokenizer and compiling fla-core on one GPU...", flush=True)
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.run([python, "warmup.py"], cwd=str(SCRIPT_DIR), env=env,
                                  stdout=log_f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"warmup failed; log: {log_path}\n{tail}")

    # DAG scheduler.
    import queue
    free_gpus = queue.Queue()
    for g in gpus:
        free_gpus.put(g)
    pending = {t[0]: t for t in tasks}
    done = set()
    running = {}  # name -> (proc, gpu, start, log_handle, log_path)

    def check_finished():
        finished = []
        for name, (proc, gpu, start, log_f, log_path) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                log_f.close()
                finished.append((name, proc, gpu, start, log_path, rc))
        for name, proc, gpu, start, log_path, rc in finished:
            del running[name]
            free_gpus.put(gpu)
            if rc != 0:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(
                    f"{name} failed on GPU {gpu} (exit {rc}) after {time.time() - start:.1f}s; "
                    f"log: {log_path}\n{tail}"
                )
            done.add(name)
            print(f"[done]  {name} on GPU {gpu} in {time.time() - start:.1f}s", flush=True)

    def ready_tasks():
        out = []
        for name, (tname, cmd, deps, prio, desc) in pending.items():
            if name in running or name in done:
                continue
            if all(d in done for d in deps):
                out.append((prio, name))
        out.sort(reverse=True)
        return [name for _, name in out]

    start_all = time.time()
    while len(done) < len(tasks):
        check_finished()
        launched = False
        for name in ready_tasks():
            if free_gpus.empty():
                break
            gpu = free_gpus.get()
            _, cmd, deps, prio, desc = pending[name]
            log_path = logs_dir / f"{name}.log"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                   "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
            log_f = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen([python] + cmd, cwd=str(SCRIPT_DIR), env=env,
                                    stdout=log_f, stderr=subprocess.STDOUT)
            running[name] = (proc, gpu, time.time(), log_f, log_path)
            print(f"[start] {name} on GPU {gpu}", flush=True)
            launched = True
        time.sleep(0.2 if not launched else 0.05)
    print(f"All GPU tasks finished in {(time.time() - start_all) / 60:.2f} min", flush=True)

    # CPU aggregation.
    run_cpu("build_experiments", ["build_experiments.py"])
    run_cpu("plot_curve", ["plot_curve.py"])
    run_cpu("analyze_errors", ["analyze_errors.py"])
    print("HW4 pipeline finished.")


if __name__ == "__main__":
    main()
