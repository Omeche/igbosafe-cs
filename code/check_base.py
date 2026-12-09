#!/usr/bin/env python3
"""Compare N-ATLaS's config with candidate Llama base models, to confirm which one it was fine-tuned from.

The model card only says "Llama-3 8B". Llama 3.1 has a 131,072-token position limit and
'llama3' RoPE scaling; Llama 3 has 8,192 and none. A matching chat template points to the
Instruct variant. Needs `huggingface-cli login` and accepted access to each gated model.
"""
import json
from huggingface_hub import hf_hub_download

MODELS = ["NCAIR1/N-ATLaS", "meta-llama/Meta-Llama-3-8B-Instruct",
          "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B"]
KEYS = ["max_position_embeddings", "rope_theta", "rope_scaling", "vocab_size", "bos_token_id", "eos_token_id"]

rows = {}
for m in MODELS:
    try:
        cfg = json.load(open(hf_hub_download(m, "config.json")))
        tc = json.load(open(hf_hub_download(m, "tokenizer_config.json")))
        rows[m] = {k: cfg.get(k) for k in KEYS}
        rows[m]["chat_template_start"] = (tc.get("chat_template") or "")[:80]
    except Exception as e:
        rows[m] = {"error": f"{type(e).__name__}: {e}"}

for m, r in rows.items():
    print(f"\n== {m}")
    for k, v in r.items():
        print(f"  {k}: {v}")

ref = rows.get("NCAIR1/N-ATLaS", {})
print("\nSame config as N-ATLaS on every key above:")
for m, r in rows.items():
    if m != "NCAIR1/N-ATLaS" and "error" not in r and "error" not in ref:
        print(f"  {m}: {all(r[k] == ref[k] for k in KEYS)}; same chat template start: "
              f"{r['chat_template_start'] == ref['chat_template_start']}")
