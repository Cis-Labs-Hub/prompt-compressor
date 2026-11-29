"""Train an LLMLingua-2-compatible token-level compressor (label 1 = keep).

Usage (Colab):
  python train.py --data /content/labels/labels.jsonl --base google-bert/bert-base-multilingual-cased \
                  --out /content/ckpt-mbert --epochs 3
QC filters follow the LLMLingua-2 spirit (drop teacher outputs that paraphrase or
truncate): finish=='stop', variation<=0.10, 0.08<=keep_ratio<=0.92, >=30 words.
"""
import argparse, hashlib, json, os, random, string, time
import numpy as np, torch
from collections import defaultdict
from transformers import (AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)

from common import align, word_segmenter

def build_encoder(base, max_len=512):
    tok = AutoTokenizer.from_pretrained(base)
    # llmlingua adds [NEW0]..[NEW99] at load time and maps multi-piece force tokens (e.g. "\n") to
    # [NEW{i}] by their position in force_tokens. Train with the same tokens so the newline marker's
    # embedding is learned instead of random at inference.
    NEW = [f"[NEW{i}]" for i in range(100)]
    tok.add_special_tokens({"additional_special_tokens": NEW})
    seg = word_segmenter(tok)
    xlmr = "xlm-roberta" in base

    def newline_mode(r):
        u = random.Random("nl" + r["id"]).random()
        if u < 0.3:
            return None                      # no force tokens: newline is plain whitespace
        if u < 0.8:
            return "[NEW0]"                  # force_tokens=["\n", ...] (the common case)
        return NEW[1 + int((u - 0.8) / 0.05)]  # "\n" at positions 1-4

    def xlmr_group(toks, per_token):
        """llmlingua's XLM-R rule: a token starts a new word if it starts with '▁', is punctuation or a
        marker. per_token=True (zh/ja, which have no '▁' word starts) aligns at token granularity."""
        words, groups = [], []
        for i, t in enumerate(toks):
            if per_token or t in string.punctuation or t.startswith("▁") or t in NEW or not words or words[-1] in NEW:
                words.append(t if t in NEW else t.lstrip("▁")); groups.append([i])
            else:
                words[-1] += t; groups[-1].append(i)
        return words, groups

    def encode(r):
        mode = newline_mode(r)
        lines = r["text"].split("\n")
        if xlmr:  # re-align the teacher output under XLM-R word segmentation
            cjk = r["lang"] in ("cmn_Hani", "jpn_Jpan", "zh", "ja")
            toks = []
            for li, line in enumerate(lines):
                if li and mode:
                    toks.append(mode)
                toks += tok.tokenize(line)
            ow, groups = xlmr_group(toks, cjk)
            cw, _ = xlmr_group(tok.tokenize(r["compressed"]), cjk)
            content = [w for w in range(len(ow)) if ow[w] not in NEW]
            wl, _ = align([ow[w] for w in content], cw)
            word_label = {w: wl[n] for n, w in enumerate(content)}
            tl = [0] * len(toks)
            for w, g in enumerate(groups):
                for i in g:
                    tl[i] = word_label.get(w, -100)
            ids = tok.convert_tokens_to_ids(toks)[: max_len - 2]
            tl = tl[: max_len - 2]
            # llmlingua <= 0.2.2 builds TokenClfDataset without model_name, so XLM-R models get the literal
            # "[CLS]"/"[SEP]" strings -> <unk> ids at inference. Train on both forms (seeded per row) so the
            # model is robust to today's llmlingua and to a future fix that sends <s> ... </s>.
            if random.Random("ends" + r["id"]).random() < 0.5:
                input_ids = [tok.unk_token_id] + ids + [tok.unk_token_id]
            else:
                input_ids = [tok.cls_token_id] + ids + [tok.sep_token_id]
            labels = [-100] + tl + [-100]
            return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels,
                    "source": r["source"], "lang": r["lang"]}
        words, wlabels, k = [], [], 0
        for li, line in enumerate(lines):
            if li and mode:
                words.append(mode); wlabels.append(-100)
            w = seg(line)
            words += w; wlabels += r["labels"][k:k + len(w)]; k += len(w)
        if k != len(r["labels"]):  # segmentation mismatch: fall back to the stored words
            words, wlabels = r["words"], r["labels"]
        enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len)
        labels = [-100 if wid is None else wlabels[wid] for wid in enc.word_ids()]
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels,
                "source": r["source"], "lang": r["lang"]}

    return tok, encode


def main():
    from datasets import Dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/labels/labels.jsonl")
    ap.add_argument("--base", default="google-bert/bert-base-multilingual-cased")
    ap.add_argument("--out", default="/content/ckpt-mbert")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-var", type=float, default=0.10)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N rows")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N optimizer steps")
    args = ap.parse_args()
    t0 = time.time()

    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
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


    tok, encode = build_encoder(args.base, args.max_len)

    train = [encode(r) for r in rows if not is_val(r)]
    val = [encode(r) for r in rows if is_val(r)]
    print(f"[data] train={len(train)} val={len(val)} ({time.time()-t0:.0f}s)", flush=True)
    cols = ["input_ids", "attention_mask", "labels"]
    dtrain = Dataset.from_list([{k: x[k] for k in cols} for x in train])
    dval = Dataset.from_list([{k: x[k] for k in cols} for x in val])

    model = AutoModelForTokenClassification.from_pretrained(
        args.base, num_labels=2, id2label={0: "drop", 1: "keep"}, label2id={"drop": 0, "keep": 1})
    model.resize_token_embeddings(len(tok))  # +100 [NEWi] rows, same layout llmlingua expects
    print(f"[model] vocab rows = {model.get_input_embeddings().weight.shape[0]}", flush=True)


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


    # transformers 5.x renamed warmup_ratio -> warmup_steps (float < 1 = ratio) and
    # group_by_length -> train_sampling_strategy="group_by_length"; support both.
    import inspect
    tp = inspect.signature(TrainingArguments.__init__).parameters
    compat = ({"warmup_ratio": 0.06} if "warmup_ratio" in tp else {"warmup_steps": 0.06})
    compat.update({"group_by_length": True} if "group_by_length" in tp
                  else {"train_sampling_strategy": "group_by_length"})
    strat = "steps" if args.max_steps > 0 else "epoch"
    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum, per_device_eval_batch_size=64,
        weight_decay=0.01, lr_scheduler_type="cosine", bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(), eval_strategy=strat, save_strategy=strat,
        eval_steps=max(1, args.max_steps), save_steps=max(1, args.max_steps),
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="auc",
        logging_steps=100 if args.max_steps <= 0 else 5, report_to=[], seed=args.seed, dataloader_num_workers=2,
        **compat)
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
