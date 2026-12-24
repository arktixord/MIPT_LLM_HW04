"""Shared helpers for HW4: DPO/GRPO on math problems.

Pure-Python parts (prompts, answer extraction, reward) work without torch/transformers.
"""
import json
import os
import random
import re
import sys
from pathlib import Path

# Qwen3.5 Gated DeltaNet kernels (fla-core / hub FLA) fail on T4 during training
# (NaN gradients or triton out-of-shared-memory in backward). Force the pure-PyTorch
# reference implementation, which is slower but stable on this GPU.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.modules.setdefault("fla", None)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import score as score_lib  # noqa: E402
from score import extract_answer, is_correct  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-0.8B"

ATTENTION_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
]
MLP_TARGETS = ["gate_proj", "up_proj", "down_proj"]
ALL_TARGETS = ATTENTION_TARGETS + MLP_TARGETS

PROMPT_TEMPLATE = (
    "Solve the math problem using short plain-text arithmetic (no LaTeX, no long "
    "explanations). End with a final line '#### <number>'.\n\n"
    "Problem: {question}"
)

# Partial match for early stopping; score.py uses the same number syntax.
_PARTIAL_ANSWER_RE = re.compile(r"####\s*(-?)\s*\$?\s*(-?)\s*(\d[\d,]*(?:\.\d+)?)")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_messages(question):
    return [{"role": "user", "content": PROMPT_TEMPLATE.format(question=question)}]


def prompt_text_for(question):
    return PROMPT_TEMPLATE.format(question=question)


def apply_chat_template(tokenizer, messages, add_generation_prompt):
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def select_tasks(rows, num_tasks, seed=42):
    """Deterministic train subset shared by DPO pair generation and GRPO training."""
    ordered = sorted(rows, key=lambda r: r["id"])
    if num_tasks <= 0 or num_tasks >= len(ordered):
        return ordered
    selected = random.Random(seed).sample(ordered, num_tasks)
    selected.sort(key=lambda r: r["id"])
    return selected


def completion_to_text(completion):
    """TRL may pass a string, a list of message dicts, or a message-like object."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        if "content" in completion:
            return completion_to_text(completion["content"])
        if "text" in completion:
            return str(completion["text"])
        return json.dumps(completion, ensure_ascii=False)
    if isinstance(completion, (list, tuple)):
        if completion and all(isinstance(x, dict) for x in completion):
            assistant = [x for x in completion if x.get("role") == "assistant"]
            chosen = assistant[-1] if assistant else completion[-1]
            return completion_to_text(chosen.get("content", chosen))
        return "".join(completion_to_text(x) for x in completion)
    if hasattr(completion, "content"):
        return completion_to_text(completion.content)
    return str(completion)


def make_reward_func(format_bonus=0.1):
    """Verifiable reward: 1 for a correct final number, plus optional small format bonus."""

    def math_reward(completions, **kwargs):
        texts = [completion_to_text(c) for c in completions]
        answers = kwargs.get("answer", kwargs.get("answers"))
        if answers is None:
            raise ValueError(
                "GRPOTrainer did not pass the dataset column 'answer' to the reward function; "
                f"available keys: {sorted(kwargs.keys())}"
            )
        if not isinstance(answers, (list, tuple)):
            answers = [answers] * len(texts)
        answers = list(answers)
        if len(answers) == 1 and len(texts) > 1:
            answers = answers * len(texts)
        if len(answers) != len(texts):
            if len(texts) % len(answers) == 0:
                groups = len(texts) // len(answers)
                expanded = []
                for a in answers:
                    expanded.extend([a] * groups)
                answers = expanded
            else:
                raise ValueError(f"answer batch {len(answers)} != completions {len(texts)}")
        rewards = []
        for text, ref in zip(texts, answers):
            reward = 1.0 if is_correct(text, ref) else 0.0
            if format_bonus and extract_answer(text) is not None:
                reward += format_bonus
            rewards.append(float(reward))
        return rewards

    math_reward.__name__ = "math_reward"
    return math_reward


def math_answer_done(text):
    """Stop after a complete number following '####' (wait one token after digits)."""
    m = _PARTIAL_ANSWER_RE.search(text)
    if not m:
        return False
    end = m.end()
    if end >= len(text):
        return False  # number may continue with more digits or a decimal part
    nxt = text[end]
    if nxt.isdigit() or nxt in ".,":
        return False
    return True


# ------------------------- ML stack (imported lazily) -------------------------

def get_torch():
    import torch
    return torch


def load_tokenizer(model_id=MODEL_ID):
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "right":
        tokenizer.padding_side = "right"
    return tokenizer


def load_causal_lm(model_id=MODEL_ID, dtype=None, quantization_config=None,
                   device_map=None, trust_remote_code=True):
    from transformers import AutoModelForCausalLM
    kwargs = {}
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    if device_map is not None:
        kwargs["device_map"] = device_map
    if dtype is None:
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    attempts = [dict(kwargs, torch_dtype=dtype), dict(kwargs, dtype=dtype)]
    last_exc = None
    for kw in attempts:
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except (TypeError, ValueError) as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "torch_dtype" not in msg and "dtype" not in msg and "unexpected keyword" not in msg:
                raise
    if "trust_remote_code" in kwargs:
        for kw in attempts:
            kw.pop("trust_remote_code", None)
            try:
                return AutoModelForCausalLM.from_pretrained(model_id, **kw)
            except (TypeError, ValueError) as exc:
                last_exc = exc
    raise last_exc


def resolve_dtype(name):
    torch = get_torch()
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def load_inference_model(adapter, model_id=MODEL_ID, dtype_name="float16", device=None):
    torch = get_torch()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = resolve_dtype(dtype_name) if device != "cpu" else torch.float32
    model = load_causal_lm(model_id, dtype=dtype)
    if adapter and str(adapter).lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    return model, load_tokenizer(model_id), device


def build_config(cls, **kwargs):
    from dataclasses import fields
    try:
        allowed = {f.name for f in fields(cls)}
    except TypeError:
        return cls(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    dropped = sorted(set(kwargs) - set(filtered))
    if dropped:
        print(f"[config] {cls.__name__}: ignoring unsupported fields {dropped}")
    return cls(**filtered)


def make_trainer(cls, **kwargs):
    import inspect
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" in params and "tokenizer" not in params:
        if "tokenizer" in kwargs:
            kwargs["processing_class"] = kwargs.pop("tokenizer")
    if "tokenizer" not in params and "processing_class" not in params:
        kwargs.pop("tokenizer", None)
        kwargs.pop("processing_class", None)
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return cls(**kwargs)


def chat_eos_token_ids(tokenizer):
    ids = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, (list, tuple)):
        ids.extend(int(x) for x in eos if isinstance(x, int))
    unk = getattr(tokenizer, "unk_token_id", None)
    for tok in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
        except Exception:
            continue
        if isinstance(tid, int) and tid != unk and tid not in ids:
            ids.append(tid)
    return ids or None


try:
    from transformers import StoppingCriteria as _TransformersStoppingCriteria
except Exception:  # keep common.py importable without the ML stack for CPU tests
    class _TransformersStoppingCriteria:
        pass


class MathStoppingCriteria(_TransformersStoppingCriteria):
    def __init__(self, tokenizer, prompt_len):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        torch = get_torch()
        generated = input_ids[:, self.prompt_len:]
        done = []
        for row in generated:
            text = self.tokenizer.decode(row, skip_special_tokens=True)
            done.append(math_answer_done(text))
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def generate_texts(model, tokenizer, prompts, batch_size=16, max_new_tokens=256,
                   do_sample=False, temperature=1.0, top_p=1.0, max_prompt_length=512,
                   device=None, stop_on_answer=True, seed=None):
    torch = get_torch()
    if device is None:
        device = next(model.parameters()).device
    results = [None] * len(prompts)
    old_side = tokenizer.padding_side
    old_trunc_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": chat_eos_token_ids(tokenizer),
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    try:
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idxs = order[start:start + batch_size]
                batch_prompts = [prompts[i] for i in idxs]
                inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=max_prompt_length,
                                   add_special_tokens=False)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                prompt_len = inputs["input_ids"].shape[1]
                criteria = []
                if stop_on_answer:
                    criteria = [MathStoppingCriteria(tokenizer, prompt_len)]
                out = model.generate(**inputs, stopping_criteria=criteria, **gen_kwargs)
                for j, orig_i in enumerate(idxs):
                    gen_ids = out[j, prompt_len:]
                    results[orig_i] = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    finally:
        tokenizer.padding_side = old_side
        tokenizer.truncation_side = old_trunc_side
    return results


def predict_rows(model, tokenizer, rows, batch_size=16, max_new_tokens=256, device=None,
                 max_prompt_length=512):
    prompts = [
        apply_chat_template(tokenizer, build_messages(r["question"]), add_generation_prompt=True)
        for r in rows
    ]
    texts = generate_texts(
        model, tokenizer, prompts, batch_size=batch_size,
        max_new_tokens=max_new_tokens, do_sample=False, device=device, stop_on_answer=True,
        max_prompt_length=max_prompt_length,
    )
    out = []
    for row, text in zip(rows, texts):
        out.append({"id": row["id"], "text": text, "answer": extract_answer(text)})
    return out
