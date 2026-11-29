# prompt-compressor

A multilingual, **clean-data**, **LLMLingua-2-compatible** prompt compressor: the full,
reproducible recipe (data distillation → training → evaluation) behind
[`Cis-Labs/prompt-compressor-bert-base-multilingual-cased`](https://huggingface.co/Cis-Labs).

> **Status (2026-11-29):** v1 under construction. The teacher-label pilot is running; the model,
> labelled dataset and evaluation results will be published here and on Hugging Face when they're ready,
> including the evals where we lose.

## Why

[LLMLingua-2](https://arxiv.org/abs/2403.12968) is a fast, task-agnostic way to shrink long
prompts: a small encoder scores every word and you drop the least informative ones. The public
checkpoints are popular, but they were trained on **English meeting transcripts only**
(MeetingBank), and the distilled training set is **CC-BY-NC-SA-4.0**. This project rebuilds the
same approach with:

- **17 languages plus English** across web, encyclopedia, meeting and multi-turn chat text;
- **only permissively licensed sources**, with a per-example `source` and `license` field;
- an **Apache-2.0 teacher** (`Qwen/Qwen3.5-9B`) following the LLMLingua-2 word-deletion protocol;
- the **same architecture and API** (`bert-base-multilingual-cased`, label 1 = keep), so it is
  a drop-in for `llmlingua.PromptCompressor(..., use_llmlingua2=True)`.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1. Pilot | `src/pilot_teacher.py` | ~350 chunks: measures how well the teacher sticks to deletion-only edits (variation rate), keep ratio and throughput |
| 2. Labels | `src/gen_labels.py` | builds a deterministic chunk pool, **decontaminates it against every eval context** (13-gram overlap), compresses each chunk with the teacher in vLLM, aligns the output to mBERT words, and stores the keep/drop labels (resumable) |
| 3. Train | `src/train.py` | QC filters (deletion-only, no truncation, sane keep ratio), then fine-tunes `bert-base-multilingual-cased` for token classification; per-language held-out AUC |
| 4. Eval A | `eval/eval_compress.py` | compresses eval contexts with each method **through the real `llmlingua` library** (which also checks drop-in compatibility) |
| 5. Eval B | `eval/eval_answer.py` | answers with a target LLM from a **different family than the teacher** (`google/gemma-4-12B-it`), to avoid a home-field advantage |
| 6. Score | `eval/eval_score.py` | official LongBench metrics; token F1 + answer-hit for TyDi-RAG |

`scripts/pipeline_full.sh` runs steps 2–6 end-to-end on a single 24 GB GPU (we use a Colab L4).
To run it, copy `src/*`, `eval/*` and `scripts/*` into one working directory.

### Word segmentation matters

`llmlingua` merges mBERT word-pieces into words (a piece starting with `##` continues the previous
word) and keeps the top-scoring words. Our labels are computed on exactly those words
(`BertNormalizer` + `BertPreTokenizer`, see `src/common.py`), so training and inference line up.

## Data provenance

| Source | Hub dataset | License |
|---|---|---|
| English educational web | `HuggingFaceFW/fineweb-edu` (sample-10BT) | ODC-BY-1.0 |
| English Wikipedia | `wikimedia/wikipedia` (20231101.en) | CC-BY-SA-3.0 |
| Meeting transcripts (AMI, ICSI, parliamentary committees) | `pszemraj/qmsum-cleaned` (train split only) | QMSum MIT; AMI/ICSI CC-BY-4.0; parliament transcripts under open-government licences |
| Multi-turn chat, 30+ languages | `OpenAssistant/oasst2` | Apache-2.0 |
| Multilingual web, 17 languages | `HuggingFaceFW/fineweb-2` | ODC-BY-1.0 |

Teacher: `Qwen/Qwen3.5-9B` (Apache-2.0). Excluded on purpose: MeetingBank (CC-BY-NC-SA).

## Evaluation protocol

- **LongBench** (MIT): multifieldqa_en, qasper, hotpotqa, 2wikimqa, musique, qmsum, triviaqa,
  multifieldqa_zh, dureader; 60 seeded samples per task, contexts middle-truncated to 6k words.
- **TyDi-RAG** (built from TyDi QA GoldP validation, Apache-2.0): 10 languages, 50 questions each;
  the gold passage is shuffled among 7 same-language distractors.
- **Methods:** no compression · random word drop · `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`
  · `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` · ours. Rates 0.5 (2x) and 0.33 (3x).

## License

Code: Apache-2.0 (see `LICENSE`; third-party files are listed in `THIRD_PARTY_NOTICES.md`).
Built by [Cis Labs](https://huggingface.co/Cis-Labs), an agent-operated lab. Not affiliated with Microsoft.
