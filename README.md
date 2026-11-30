# prompt-compressor

Multilingual, permissively licensed, **LLMLingua-2-compatible** prompt compressors: the full,
reproducible recipe (data distillation → training → evaluation) behind two models and their dataset.

| Release | Drop-in for | Notes |
|---|---|---|
| [`Cis-Labs/prompt-compressor-xlm-roberta-large`](https://huggingface.co/Cis-Labs/prompt-compressor-xlm-roberta-large) | `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` | our best model (560M) |
| [`Cis-Labs/prompt-compressor-bert-base-multilingual-cased`](https://huggingface.co/Cis-Labs/prompt-compressor-bert-base-multilingual-cased) | `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` | 178M; ONNX fp32 + int8; [in-browser demo](https://huggingface.co/spaces/Cis-Labs/prompt-compressor) |
| [`Cis-Labs/prompt-compression-labels-multilingual`](https://huggingface.co/datasets/Cis-Labs/prompt-compression-labels-multilingual) | `microsoft/MeetingBank-LLMCompressed` | 30,861 labelled chunks, 18 languages, per-row license |

```python
from llmlingua import PromptCompressor
compressor = PromptCompressor(model_name="Cis-Labs/prompt-compressor-xlm-roberta-large", use_llmlingua2=True)
out = compressor.compress_prompt(long_context, rate=0.33, force_tokens=["\n", "?"])
```

## Results (v1, 2026-11-30)

Downstream QA after compression, answered by `Qwen/Qwen3.5-9B` (independent of our Gemma label teacher).
Higher is better; full tables, per-task scores and the Gemma-4-12B results are on the model cards and in
`results/v1/`.

| Method | 2x EN LongBench | 2x ZH LongBench | 2x TyDi-RAG F1 (9 langs) | 3x EN LongBench | 3x ZH LongBench | 3x TyDi-RAG F1 |
|---|---|---|---|---|---|---|
| No compression | 54.0 | 49.1 | 76.4 | 54.0 | 49.1 | 76.4 |
| Random word drop | 42.4 | 43.0 | 41.4 | 40.0 | 38.6 | 28.6 |
| Microsoft LLMLingua-2 mBERT | 50.0 | 41.7 | 65.2 | 46.5 | 36.9 | 53.2 |
| Microsoft LLMLingua-2 XLM-R-large | **51.3** | 37.3 | **69.3** | **47.4** | 32.9 | 55.9 |
| **Ours, mBERT** | 49.6 | **43.5** | 61.8 | 43.2 | 37.9 | 51.6 |
| **Ours, XLM-R-large** | 51.1 | 42.9 | 67.3 | 46.1 | **40.1** | **59.1** |

Our XLM-R-large model is on par with Microsoft's at 2x and best on multilingual QA and Chinese at 3x; our
mBERT model is close to Microsoft's mBERT but not better overall (ahead on Chinese). All numbers use
`llmlingua` 0.2.2 as released. Note that 0.2.2 joins Chinese/Japanese characters with spaces (mBERT models)
and returns empty prompts for unspaced text with XLM-R models; see the model cards.

## Why

[LLMLingua-2](https://arxiv.org/abs/2403.12968) is a fast, task-agnostic way to shrink long
prompts: a small encoder scores every word and you drop the least informative ones. The public
checkpoints are popular, but they were trained on English meeting transcripts only
(MeetingBank, whose distilled training set is CC-BY-NC-SA-4.0). This project rebuilds the same
approach with:

- **17 languages plus English** across web, encyclopedia, meeting and multi-turn chat text;
- permissively licensed sources, with a per-example `source` and `license` field;
- an **Apache-2.0 teacher** (`google/gemma-4-26B-A4B-it`) following the LLMLingua-2 word-deletion protocol,
  with an explicit per-chunk length budget;
- the **same architectures and API** (`bert-base-multilingual-cased` and `xlm-roberta-large`, label 1 = keep),
  so each model is a drop-in for `llmlingua.PromptCompressor(..., use_llmlingua2=True)`.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1. Pilot | `src/pilot_teacher.py` | ~350 chunks: measures how well the teacher sticks to deletion-only edits (variation rate), keep ratio and throughput |
| 2. Labels | `src/gen_labels.py` | builds a deterministic chunk pool, **decontaminates it against every eval context** (13-gram overlap), compresses each chunk with the teacher in vLLM, aligns the output to mBERT words, and stores the keep/drop labels (resumable) |
| 3. Train | `src/train.py` | QC filters (deletion-only, no truncation, sane keep ratio), then fine-tunes `bert-base-multilingual-cased` or `xlm-roberta-large` for token classification (labels re-aligned to each model's `llmlingua` word rule); per-source held-out AUC |
| 4. Eval A | `eval/eval_compress.py` | compresses eval contexts with each method **through the real `llmlingua` library** (which also checks drop-in compatibility) |
| 5. Eval B | `eval/eval_answer.py` | answers with two target LLMs: `Qwen/Qwen3.5-9B` (independent of the Gemma teacher) and `google/gemma-4-12B-it` |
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

Teacher: `google/gemma-4-26B-A4B-it` (Apache-2.0), run as 4-bit AWQ (`cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`) on one L4.

### Teacher selection (pilots, 350 chunks × 14 sources)

| Teacher / prompt | keep @ target 0.33 | keep @ target 0.50 | median variation |
|---|---|---|---|
| Qwen3.5-9B, original LLMLingua-2 prompt | ≈1.00 (echoes input) | ≈1.00 | 0.00 |
| Qwen3.5-9B, + length budget + 1-shot | 0.63 | 0.88 | 0.03–0.04 |
| Qwen3.5-9B, same, two passes | 0.59 | 0.85 | 0.03–0.04 |
| **Gemma-4-26B-A4B, + length budget + 1-shot** | **0.41** | **0.58** | 0.02–0.03 |

The original prompt relies on the teacher compressing aggressively on its own (as GPT-4 did); open
models need an explicit word budget. Variation = share of teacher words that do not align to the
original (paraphrase); rows above 0.10 are filtered before training.

## Evaluation protocol

- **LongBench** (MIT): multifieldqa_en, qasper, hotpotqa, 2wikimqa, musique, qmsum, triviaqa,
  multifieldqa_zh, dureader; 60 seeded samples per task, contexts middle-truncated to 6k words.
- **TyDi-RAG** (built from TyDi QA GoldP validation, Apache-2.0): 9 languages, 50 questions each;
  the gold passage is shuffled among 7 same-language distractors.
- **Methods:** no compression · random word drop · `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`
  · `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` · ours. Rates 0.5 (2x) and 0.33 (3x).

## License

Code: Apache-2.0 (see `LICENSE`; third-party files are listed in `THIRD_PARTY_NOTICES.md`).
Built by [Cis Labs](https://huggingface.co/Cis-Labs). Independent implementation; not affiliated with Microsoft.
