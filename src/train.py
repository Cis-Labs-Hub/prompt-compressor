"""Train an LLMLingua-2-compatible token-level compressor (label 1 = keep).

Usage (Colab):
  python train.py --data /content/labels/labels.jsonl --base google-bert/bert-base-multilingual-cased \
                  --out /content/ckpt-mbert --epochs 3
QC filters follow the LLMLingua-2 spirit (drop teacher outputs that paraphrase or
truncate): finish=='stop', variation<=0.10, 0.08<=keep_ratio<=0.92, >=30 words.
"""
import argparse, hashlib, json, os, time
import numpy as np, torch
from collections import defaultdict
from transformers import (AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)
from datasets import Dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/labels/labels.jsonl")
    ap.add_argument("--base", default="google-bert/bert-base-multilingual-cased")
    ap.add_argument("--out", default="/content/ckpt-mbert")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-var", type=float, default=0.10)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()

    rows = [json.loads(l) for l in open(args.data)]
    n0 = len(rows)
    rows = [r for r in rows if r.get("finish") == "stop" and r["variation"] <= args.max_var
            and 0.08 <= r["keep_ratio"] <= 0.92 and r["n_orig"] >= 30]
    print(f"[qc] kept {len(rows)}/{n0}", flush=True)
    qc = defaultdict(lambda: [0, 0.0])
    for r in rows:
        qc[r["source"]][0] += 1; qc[r["source"]][1] += r["keep_ratio"]
    for k, (n, s) in sorted(qc.items()):
        print(f"[qc] {k:16s} n={n:5d} mean_keep={s/n:.2f}", flush=True)


    def is_val(r):
        return int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 1000 < args.val_frac * 1000


    tok = AutoTokenizer.from_pretrained(args.base)


    def encode(r):
        enc = tok(r["words"], is_split_into_words=True, truncation=True, max_length=args.max_len)
        labels, prev = [], None
        for wid in enc.word_ids():
            labels.append(-100 if wid is None else r["labels"][wid])
        enc["labels"] = labels
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels,
                "source": r["source"], "lang": r["lang"]}


    train = [encode(r) for r in rows if not is_val(r)]
    val = [encode(r) for r in rows if is_val(r)]
    print(f"[data] train={len(train)} val={len(val)} ({time.time()-t0:.0f}s)", flush=True)
    cols = ["input_ids", "attention_mask", "labels"]
    dtrain = Dataset.from_list([{k: x[k] for k in cols} for x in train])
    dval = Dataset.from_list([{k: x[k] for k in cols} for x in val])

    model = AutoModelForTokenClassification.from_pretrained(
        args.base, num_labels=2, id2label={0: "drop", 1: "keep"}, label2id={"drop": 0, "keep": 1})


    def metrics(p):
        logits, labels = p
        probs = torch.softmax(torch.tensor(logits).float(), -1)[..., 1].numpy()
        m = labels != -100
        y, s = labels[m], probs[m]
        pred = (s > 0.5).astype(int)
        tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        from sklearn.metrics import roc_auc_score
        return {"acc": float((pred == y).mean()), "f1_keep": float(f1), "auc": float(roc_auc_score(y, s))}


    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.bs, per_device_eval_batch_size=64, warmup_ratio=0.06,
        weight_decay=0.01, lr_scheduler_type="cosine", bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(), eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="auc",
        logging_steps=100, report_to=[], seed=args.seed, dataloader_num_workers=2,
        group_by_length=True)
    tr = Trainer(model=model, args=targs, train_dataset=dtrain, eval_dataset=dval,
                 data_collator=DataCollatorForTokenClassification(tok), compute_metrics=metrics)
    tr.train()
    final = tr.evaluate()
    print("[eval] overall", json.dumps(final), flush=True)

    # Per-source / per-language held-out metrics
    pred = tr.predict(dval)
    probs = torch.softmax(torch.tensor(pred.predictions).float(), -1)[..., 1].numpy()
    from sklearn.metrics import roc_auc_score
    per = {}
    for key in ["source", "lang"]:
        groups = defaultdict(list)
        for i, x in enumerate(val):
            groups[x[key]].append(i)
        for g, idx in sorted(groups.items()):
            lab = pred.label_ids[idx]; pr = probs[idx]; m = lab != -100
            y, s = lab[m], pr[m]
            if len(set(y.tolist())) < 2:
                continue
            per[f"{key}:{g}"] = {"n": len(idx), "auc": round(float(roc_auc_score(y, s)), 4),
                                 "acc": round(float(((s > 0.5) == y).mean()), 4)}
            print(f"[eval] {key}:{g:14s} n={len(idx):4d} auc={per[f'{key}:{g}']['auc']:.4f} "
                  f"acc={per[f'{key}:{g}']['acc']:.4f}", flush=True)

    final_dir = os.path.join(args.out, "final")
    tr.save_model(final_dir); tok.save_pretrained(final_dir)
    json.dump({"overall": final, "per_group": per, "n_train": len(train), "n_val": len(val),
               "args": vars(args)}, open(os.path.join(args.out, "train_metrics.json"), "w"), indent=2)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)



if __name__ == "__main__":
    main()
