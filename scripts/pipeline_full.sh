#!/bin/bash
# Full product-#1 pipeline on one Colab L4 VM. Each stage is resumable/skip-if-done.
# Stages: install -> gen labels (teacher) -> train mBERT compressor -> eval (A compress, B answer, C score)
# Usage: nohup bash pipeline_full.sh [STAGES] > pipeline.log 2>&1 &   (default STAGES="gen train evalA evalB score")
STAGES=${1:-"gen train evalA evalB score"}
cd /content
OURS=/content/prompt-compressor-bert-base-multilingual-cased   # path must contain the mBERT name (llmlingua dispatch)
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
if ! python -c "import vllm" 2>/dev/null; then stamp install; pip install -q vllm 2>&1 | tail -2; fi
pip install -q llmlingua jieba rouge fuzzywuzzy 2>&1 | tail -2
pip list 2>/dev/null | grep -i -E "^(vllm|torch|transformers|datasets|llmlingua) " 
for S in $STAGES; do
  case $S in
    gen)   stamp gen;   python gen_labels.py --out-dir /content/labels || exit 1 ;;
    train) stamp train; python train.py --data /content/labels/labels.jsonl --out /content/ckpt-mbert || exit 1
           rm -rf $OURS && cp -r /content/ckpt-mbert/final $OURS ;;
    evalA) stamp evalA; python eval_compress.py --methods random,ms-mbert,ms-xlmr,ours --ours $OURS \
             --n-per-task 60 --n-per-lang 50 --out /content/eval/compressed.jsonl || exit 1 ;;
    evalB) stamp evalB; python eval_answer.py --inp /content/eval/compressed.jsonl --out /content/eval/answers.jsonl || exit 1 ;;
    score) stamp score; python eval_score.py --inp /content/eval/answers.jsonl --out /content/eval/scores.json ;;
  esac
done
stamp ALL_DONE
