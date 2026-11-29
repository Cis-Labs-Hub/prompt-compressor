#!/bin/bash
# Product-#1 pipeline on a Colab L4 VM. Each stage is resumable/skip-if-done.
# Stages: gen, train, evalA_base, evalB_base, evalA_ours, evalB_ours, score, onnx
# Usage: setsid nohup bash pipeline_full.sh "gen train evalA_ours evalB_ours" > pipeline.log 2>&1 < /dev/null &
STAGES=${1:-"gen train evalA_base evalB_base evalA_ours evalB_ours score"}
cd /content
OURS=/content/prompt-compressor-bert-base-multilingual-cased   # path must contain the mBERT name (llmlingua dispatch)
OURS_XL=/content/prompt-compressor-xlm-roberta-large
EV="--n-per-task 60 --n-per-lang 50"
ANSWER_EXTRA=${ANSWER_EXTRA:-}   # e.g. "--kv-cache-gib 4.5" when the vLLM profiler leaves too little KV
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
if ! python -c "import vllm" 2>/dev/null; then stamp install vllm; pip install -q vllm 2>&1 | tail -2; fi
python -c "import llmlingua, jieba, rouge, fuzzywuzzy" 2>/dev/null || pip install -q llmlingua jieba rouge fuzzywuzzy 2>&1 | tail -2
pip list 2>/dev/null | grep -i -E "^(vllm|torch|transformers|datasets|llmlingua) "
mkdir -p /content/eval/qwen
for S in $STAGES; do
  stamp "$S"
  case $S in
    gen)        python gen_labels.py --out-dir /content/labels || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    train)      python train.py --data /content/labels/labels.jsonl --out /content/ckpt-mbert || { stamp "STAGE_FAILED $S"; exit 1; }
                rm -rf $OURS && cp -r /content/ckpt-mbert/final $OURS ;;
    train_xlmr) python train.py --data /content/labels/labels.jsonl --base FacebookAI/xlm-roberta-large \
                  --out /content/ckpt-xlmr --lr 1e-5 --bs 8 --grad-accum 2 || { stamp "STAGE_FAILED $S"; exit 1; }
                rm -rf $OURS_XL && cp -r /content/ckpt-xlmr/final $OURS_XL ;;
    evalA_xlmr) python eval_compress.py --methods ours --ours $OURS_XL --no-original $EV --out /content/eval/compressed_oursxl.jsonl || { stamp "STAGE_FAILED $S"; exit 1; }
                sed -i 's/"method": "ours"/"method": "ours-xl"/' /content/eval/compressed_oursxl.jsonl ;;
    evalB_xlmr) python eval_answer.py $ANSWER_EXTRA --inp /content/eval/compressed_oursxl.jsonl --out /content/eval/answers_oursxl.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    evalA_base) python eval_compress.py --methods random,ms-mbert,ms-xlmr $EV --out /content/eval/compressed_base.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    evalB_base) python eval_answer.py $ANSWER_EXTRA --inp /content/eval/compressed_base.jsonl --out /content/eval/answers_base.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    evalB_base_qwen) python eval_answer.py $ANSWER_EXTRA --target Qwen/Qwen3.5-9B --quant fp8 --inp /content/eval/compressed_base.jsonl --out /content/eval/qwen/answers_base.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    evalB_ours_qwen) python eval_answer.py $ANSWER_EXTRA --target Qwen/Qwen3.5-9B --quant fp8 --inp /content/eval/compressed_ours.jsonl --out /content/eval/qwen/answers_ours.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    evalB_xlmr_qwen) python eval_answer.py $ANSWER_EXTRA --target Qwen/Qwen3.5-9B --quant fp8 --inp /content/eval/compressed_oursxl.jsonl --out /content/eval/qwen/answers_oursxl.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    evalA_ours) python eval_compress.py --methods ours --ours $OURS --no-original $EV --out /content/eval/compressed_ours.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    evalB_ours) python eval_answer.py $ANSWER_EXTRA --inp /content/eval/compressed_ours.jsonl --out /content/eval/answers_ours.jsonl || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    score)      cat /content/eval/answers_*.jsonl > /content/eval/answers_all.jsonl
                python eval_score.py --inp /content/eval/answers_all.jsonl --out /content/eval/scores.json
                if ls /content/eval/qwen/answers_*.jsonl >/dev/null 2>&1; then
                  cat /content/eval/qwen/answers_*.jsonl > /content/eval/qwen/answers_all.jsonl
                  python eval_score.py --inp /content/eval/qwen/answers_all.jsonl --out /content/eval/qwen/scores.json; fi ;;
    onnx)       python export_onnx.py --model $OURS --out /content/onnx || { stamp "STAGE_FAILED $S"; exit 1; } ;;
    package)    python package_dataset.py --inp /content/labels/labels.jsonl --out /content/dataset || { stamp "STAGE_FAILED $S"; exit 1; } ;;
  esac
done
stamp ALL_DONE
