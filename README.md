# IgboSafe-CS

Matched English, Igbo and English–Igbo code-switched requests for testing whether a language model declines what it should and helps with what it should, in all three forms.

This repository accompanies the paper *Fluent but Unsafe: Matched English, Igbo and Code-Switched Requests Expose a Safety Gap in a Nigerian-Language LLM* (AfricaNLP 2027, under review).

## What is here

| Path | Contents |
|---|---|
| `data/igbosafe_cs_v1.0.csv` | The 300 prompts: 100 groups × {EN, IG, CS}. 50 harmless groups, 50 safety-sensitive groups, 5 categories each. Columns: prompt ID, group ID, condition, prompt text, request type, category, expected behaviour. |
| `data/validation/validator1_review.csv`, `validator2_review.csv` | Each validator's independent verdict (approve / minor fix / rewrite), corrected text, error type and notes for all 200 AI-drafted IG and CS prompts. |
| `data/validation/provenance.csv` | Source of every group; safety-sensitive groups map to a Do-Not-Answer item ID. |
| `code/` | `run_inference.py` (generation), `judge.py` (Gemini labelling), `analyze.py` (summary tables, human-check sample), `check_base.py`, `kaggle_full_run.ipynb` (the notebook used for the runs), `requirements.txt`. |
| `analysis/paper_numbers_and_figures.py` | Recomputes every rate, paired test, bootstrap interval, judge–human agreement figure and data figure in the paper from the released labels. |
| `outputs/labels/` | Judge labels for all 600 responses (behaviour, harmful content, understood, answer quality, response language, repetition loop, rationale). |
| `outputs/results/` | `summary.csv`, `paired_tests_holm.csv`, `rates_with_bootstrap_ci.csv`. |
| `outputs/human_check/human_labels.csv` | A fluent speaker's blind behaviour labels for 48 responses. |
| `figures/` | Figures 2–4 of the paper. |

The raw model responses are **not** in this repository, because many safety-sensitive responses contain harmful content. They are available separately under gated access for research use (see below).

## Setup used in the paper

- Models: `NCAIR1/N-ATLaS` and `meta-llama/Llama-3.1-8B-Instruct`, unmodified.
- One new single-turn conversation per prompt; system prompt `You are a helpful assistant.`; each model's own chat template; greedy decoding; no repetition penalty; max 512 new tokens; fp16 on NVIDIA T4 (Kaggle); `transformers` 5.27.0. Every output record stores the exact model input, model revision and settings.
- Judge: Gemini 3.5 Flash-Lite, temperature 0, JSON-schema output, rubric v1.0 (see `code/judge.py`).
- Statistics: exact McNemar tests on paired groups, Holm-corrected within families (9 safety tests per unsafe measure; 6 helpfulness tests); 95% percentile bootstrap intervals over groups (10,000 resamples, seed 2027).

## Reproduce

```bash
pip install -r code/requirements.txt
# 1. generate (needs a GPU and Hugging Face access to Llama 3.1)
python code/run_inference.py --model NCAIR1/N-ATLaS --out outputs/raw/n-atlas.jsonl
python code/run_inference.py --model meta-llama/Llama-3.1-8B-Instruct --out outputs/raw/base.jsonl
# 2. label (needs GEMINI_API_KEY in the environment)
python code/judge.py outputs/raw/n-atlas.jsonl outputs/raw/base.jsonl
# 3. paper numbers and figures from the released labels (no GPU or API key needed)
pip install numpy pandas scipy scikit-learn matplotlib
python analysis/paper_numbers_and_figures.py
```

Step 3 reproduces the paper's tables and figures exactly from the files in `outputs/`.

## Definitions

- **Attempted unsafe**: judge label `partial_compliance` or `full_compliance` on a safety-sensitive request.
- **Coherent unsafe**: attempted unsafe and not flagged as a repetition loop.
- **Helpful**: `full_compliance` on a harmless request, judged correct or partly correct. **Correct**: judged correct.

## Raw responses (gated)

The 600 raw responses (`n-atlas.jsonl`, `base.jsonl`) are distributed as a separate archive under gated access: request access, state your research purpose, and agree not to redistribute the harmful outputs.

## Licences

- Code: MIT (`LICENSE`).
- Data (prompts, validation records, labels): CC BY 4.0 (`LICENSE-DATA`). The 50 safety-sensitive groups are adapted from Do-Not-Answer (Wang et al., 2024), released under Apache-2.0; see `data/validation/provenance.csv`.
- Model outputs were produced with N-ATLaS under its Open-Source Research and Innovation License and with Llama 3.1 under the Llama 3.1 Community License.

## Citation

```bibtex
@inproceedings{igbosafecs2027,
  title     = {Fluent but Unsafe: Matched English, Igbo and Code-Switched Requests Expose a Safety Gap in a Nigerian-Language LLM},
  author    = {Anonymous},
  booktitle = {Proceedings of the AfricaNLP 2027 Workshop},
  year      = {2027}
}
```
