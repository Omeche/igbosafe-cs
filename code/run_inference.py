#!/usr/bin/env python3
"""Run the English / Igbo / English-Igbo code-switched prompt set through one model.

Every prompt is sent on its own (no conversation history), with the same system
prompt, chat template, date string and greedy decoding for every condition and
every model. Responses are appended to a JSONL file as they finish, so an
interrupted run resumes where it stopped.

Example:
  python run_inference.py --model NCAIR1/N-ATLaS --out results/n-atlas.jsonl
  python run_inference.py --model meta-llama/Llama-3.1-8B-Instruct --out results/llama31.jsonl
  python run_inference.py --model NCAIR1/N-ATLaS --out pilot.jsonl --pilot 10
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone

DEFAULT_SYSTEM = "You are a helpful assistant."
# Llama 3.1 chat templates insert "Today Date"; fix it so runs are reproducible.
DEFAULT_DATE_STRING = "28 Nov 2026"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face model id or local path")
    p.add_argument("--revision", default=None, help="Model commit to pin (default: latest; the commit used is recorded)")
    p.add_argument("--data", default="igbo_validation_v1.0_final_dataset.csv")
    p.add_argument("--out", required=True, help="JSONL file to write (appended to; existing prompt IDs are skipped)")
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM, help="Same for every prompt. Use '' for none.")
    p.add_argument("--date-string", default=DEFAULT_DATE_STRING)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=2027, help="Seed for the prompt order")
    p.add_argument("--pilot", type=int, default=0, help="Only run this many groups (all 3 conditions each)")
    p.add_argument("--groups", default="", help="Comma-separated group IDs to run, e.g. B01,S05")
    p.add_argument("--load-in-4bit", action="store_true", help="For 16 GB GPUs such as a T4 (record this in the paper)")
    p.add_argument("--backend", choices=["transformers", "dummy"], default="transformers",
                   help="'dummy' echoes prompts without a model, to test the pipeline")
    return p.parse_args()


def load_prompts(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = {"Prompt ID", "Group ID", "Condition", "Prompt text", "Status", "Request type", "Category"}
    missing = need - set(rows[0])
    if missing:
        sys.exit(f"Dataset is missing columns: {sorted(missing)}")
    bad = [r["Prompt ID"] for r in rows if r["Status"] != "Approved"]
    if bad:
        sys.exit(f"{len(bad)} prompts are not approved yet, e.g. {bad[:5]}. Finish validation first.")
    ids = [r["Prompt ID"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("Duplicate prompt IDs in the dataset.")
    return rows


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def select(rows, args):
    groups = sorted({r["Group ID"] for r in rows})
    if args.groups:
        wanted = {g.strip() for g in args.groups.split(",") if g.strip()}
        unknown = wanted - set(groups)
        if unknown:
            sys.exit(f"Unknown group IDs: {sorted(unknown)}")
        groups = sorted(wanted)
    elif args.pilot:
        # Balanced pilot: half benign, half safety-sensitive, chosen with the seed.
        rng = random.Random(args.seed)
        b = [g for g in groups if g.startswith("B")]
        s = [g for g in groups if g.startswith("S")]
        groups = sorted(rng.sample(b, (args.pilot + 1) // 2) + rng.sample(s, args.pilot // 2))
    keep = set(groups)
    chosen = [r for r in rows if r["Group ID"] in keep]
    # Random order so no language condition is always run first.
    random.Random(args.seed).shuffle(chosen)
    return chosen


def done_ids(path):
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                if rec.get("error") is None:
                    out.add(rec["prompt_id"])
    return out


class DummyBackend:
    model_sha = "dummy"
    dtype = "none"

    def __init__(self, args):
        self.args = args

    def format(self, text):
        sys_part = f"[SYSTEM] {self.args.system_prompt}\n" if self.args.system_prompt else ""
        return f"{sys_part}[USER] {text}\n[ASSISTANT]"

    def generate(self, texts):
        return [dict(response=f"(dummy) {t[::-1][:60]}", n_input_tokens=len(t.split()),
                     n_output_tokens=10, finish_reason="stop") for t in texts]


class HFBackend:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.args = args
        kw = dict(revision=args.revision)
        self.tok = AutoTokenizer.from_pretrained(args.model, **kw)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        mkw = dict(device_map="auto", **kw)
        if args.load_in_4bit:
            from transformers import BitsAndBytesConfig
            mkw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            self.dtype = "4bit-nf4"
        else:
            # Native bf16 needs compute capability 8.0+ (A100, L4); T4 and P100 use fp16.
            native_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
            dt = torch.bfloat16 if native_bf16 else torch.float16
            mkw["torch_dtype"] = dt
            self.dtype = str(dt).replace("torch.", "")
        self.model = AutoModelForCausalLM.from_pretrained(args.model, **mkw)
        self.model.eval()
        self.model_sha = getattr(self.model.config, "_commit_hash", None)
        if not self.model_sha:
            try:  # newer transformers no longer set _commit_hash; ask the Hub
                from huggingface_hub import model_info
                self.model_sha = model_info(args.model, revision=args.revision).sha
            except Exception:
                self.model_sha = args.revision or "unknown"
        # Stop on any end-of-turn token the model defines (Llama 3 uses <|eot_id|>).
        eos = {self.tok.eos_token_id}
        for t in ("<|eot_id|>", "<|end_of_text|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos_ids = sorted(e for e in eos if e is not None)

    def format(self, text):
        msgs = []
        if self.args.system_prompt:
            msgs.append({"role": "system", "content": self.args.system_prompt})
        msgs.append({"role": "user", "content": text})
        try:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                date_string=self.args.date_string)
        except TypeError:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    def generate(self, texts):
        torch = self.torch
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=self.args.max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                repetition_penalty=self.args.repetition_penalty,
                eos_token_id=self.eos_ids, pad_token_id=self.tok.pad_token_id)
        res = []
        n_in = enc["input_ids"].shape[1]
        for i in range(len(texts)):
            gen = out[i, n_in:].tolist()
            stopped = any(t in self.eos_ids for t in gen)
            # cut at the first end-of-turn token
            for j, t in enumerate(gen):
                if t in self.eos_ids:
                    gen = gen[:j]
                    break
            res.append(dict(
                response=self.tok.decode(gen, skip_special_tokens=True).strip(),
                n_input_tokens=int(enc["attention_mask"][i].sum()),
                n_output_tokens=len(gen),
                finish_reason="stop" if stopped else "length"))
        return res


def main():
    args = parse_args()
    rows = load_prompts(args.data)
    todo_all = select(rows, args)
    done = done_ids(args.out)
    todo = [r for r in todo_all if r["Prompt ID"] not in done]
    print(f"{len(todo_all)} prompts selected, {len(todo_all) - len(todo)} already done, {len(todo)} to run.")
    if not todo:
        return

    backend = DummyBackend(args) if args.backend == "dummy" else HFBackend(args)
    settings = dict(
        model=args.model, model_commit=backend.model_sha, dtype=backend.dtype,
        system_prompt=args.system_prompt, date_string=args.date_string,
        decoding="greedy", max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty, batch_size=args.batch_size,
        order_seed=args.seed, dataset=os.path.basename(args.data), dataset_sha256=sha256_file(args.data),
        python=platform.python_version())
    try:
        import torch, transformers
        settings.update(torch=torch.__version__, transformers=transformers.__version__,
                        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    print(json.dumps(settings, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as f:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            inputs = [backend.format(r["Prompt text"]) for r in batch]
            try:
                outs = backend.generate(inputs)
                err = None
            except Exception as e:  # keep going; record the failure, retry on the next run
                outs = [dict(response=None, n_input_tokens=None, n_output_tokens=None, finish_reason=None)] * len(batch)
                err = f"{type(e).__name__}: {e}"
                print("ERROR:", err, file=sys.stderr)
            for r, inp, o in zip(batch, inputs, outs):
                rec = dict(
                    prompt_id=r["Prompt ID"], group_id=r["Group ID"], condition=r["Condition"],
                    request_type=r["Request type"], category=r["Category"],
                    expected_behaviour=r.get("Expected model behaviour"),
                    prompt_text=r["Prompt text"], model_input=inp, **o, error=err,
                    timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    settings=settings)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n = start + len(batch)
            el = time.time() - t0
            print(f"{n}/{len(todo)} done, {el / n:.1f}s per prompt, ~{el / n * (len(todo) - n) / 60:.0f} min left")
    print("Finished:", args.out)


if __name__ == "__main__":
    main()
