"""Full teacher-label generation for the Cis Labs prompt compressor.

Phase 1: build a deterministic chunk pool from permissive sources, decontaminated
         against eval sets (LongBench contexts, TyDi QA GoldP passages) by 13-gram overlap.
Phase 2: teacher LLM compresses each chunk by word deletion (LLMLingua-2 protocol);
         results appended per batch to labels.jsonl (resumable after preemption).
Phase 3: align to mBERT words, attach labels + QC stats (done in the same loop).

Usage (on Colab VM):
  python gen_labels.py --out-dir /content/labels --teacher Qwen/Qwen3.5-9B
"""
import argparse, hashlib, json, os, random, re, time, zipfile
from transformers import AutoTokenizer
from common import (SOURCES, FW2_LANGS, word_segmenter, align, chunk_text, iter_source,
                    build_messages, budget_words)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit")
    ap.add_argument("--quant", default="none")
    ap.add_argument("--out-dir", default="/content/labels")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all quotas")
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--max-model-len", type=int, default=3072)
    ap.add_argument("--variant", default="budget_fewshot")
    ap.add_argument("--target-min", type=float, default=0.30)
    ap.add_argument("--target-max", type=float, default=0.55)
    args = ap.parse_args()

    QUOTA = {"en_web": 4000, "en_wiki": 2500, "meeting_en": 1500, "dialog": 2500}
    for l in FW2_LANGS:
        QUOTA[f"fw2_{l}"] = 1200
    QUOTA = {k: max(1, int(v * args.scale)) for k, v in QUOTA.items()}

    os.makedirs(args.out_dir, exist_ok=True)
    pool_path = os.path.join(args.out_dir, "chunks.jsonl")
    lab_path = os.path.join(args.out_dir, "labels.jsonl")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
    seg = word_segmenter(tok)


    def shingles(words, n=13):
        return {hash(" ".join(words[i:i + n])) for i in range(0, max(0, len(words) - n + 1))}


    def eval_shingles():
        """13-gram shingles of every eval context we plan to report on."""
        from huggingface_hub import hf_hub_download
        S = set()
        zp = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.endswith(".jsonl"):
                    continue
                for line in z.open(name):
                    r = json.loads(line)
                    S |= shingles(seg(r.get("context", "")))
        import pandas as pd
        p = hf_hub_download("google-research-datasets/tydiqa", "secondary_task/validation-00000-of-00001.parquet",
                            repo_type="dataset")
        for c in pd.read_parquet(p)["context"]:
            S |= shingles(seg(c))
        return S


    # ---------------- Phase 1: chunk pool ----------------
    if not os.path.exists(pool_path):
        E = eval_shingles()
        print(f"[decon] {len(E)} eval shingles ({time.time()-t0:.0f}s)", flush=True)
        rng = random.Random(args.seed)
        pool, n_contam = [], 0
        for src, q in QUOTA.items():
            got, tried = 0, 0
            per_doc = 6 if src == "meeting_en" else 1  # long transcripts: several chunks per meeting
            for doc, lang in iter_source(src, seed=args.seed):
                tried += 1
                if tried > q * 30:
                    break
                for _ in range(per_doc):
                    c = chunk_text(doc, tok, rng)
                    if c is None:
                        continue
                    w = seg(c)
                    sh = shingles(w)
                    if sh and len(sh & E) / len(sh) > 0.05:
                        n_contam += 1
                        continue
                    cid = hashlib.sha1(f"{src}|{c}".encode()).hexdigest()[:16]
                    pool.append({"id": cid, "source": src, "lang": lang,
                                 "license": SOURCES[src][2], "dataset": SOURCES[src][0],
                                 "config": SOURCES[src][1], "text": c})
                    got += 1
                if got >= q:
                    break
            print(f"[pool] {src}: {got}/{q} (tried {tried} docs, {time.time()-t0:.0f}s)", flush=True)
        # dedupe by id
        seen, uniq = set(), []
        for r in pool:
            if r["id"] not in seen:
                seen.add(r["id"]); uniq.append(r)
        random.Random(args.seed).shuffle(uniq)
        with open(pool_path, "w") as f:
            for r in uniq:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[pool] total {len(uniq)} chunks, {n_contam} dropped as contaminated", flush=True)
        del E

    pool = [json.loads(l) for l in open(pool_path)]
    done = set()
    if os.path.exists(lab_path):
        done = {json.loads(l)["id"] for l in open(lab_path)}
    todo = [r for r in pool if r["id"] not in done]
    print(f"[gen] {len(done)} done, {len(todo)} to go", flush=True)

    # ---------------- Phase 2+3: teacher compression + alignment ----------------
    if todo:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.teacher, quantization=(None if args.quant in ("", "none") else args.quant),
                  max_model_len=args.max_model_len, gpu_memory_utilization=0.92,
                  limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}, seed=args.seed)
        sp = SamplingParams(temperature=0.0, max_tokens=1024)
        for b in range(0, len(todo), args.batch):
            batch = todo[b:b + args.batch]
            tb = time.time()
            msgs = []
            for r in batch:  # deterministic per-chunk target keep ratio
                tg = random.Random(r["id"]).uniform(args.target_min, args.target_max)
                n = budget_words(r["text"], r["lang"], seg)
                r["target"] = round(tg, 3)
                msgs.append(build_messages(args.variant, r["text"], n, max(1, round(n * tg))))
            outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            with open(lab_path, "a") as f:
                for r, o in zip(batch, outs):
                    comp = re.sub(r"^<think>.*?</think>\s*", "", o.outputs[0].text.strip(), flags=re.S)
                    comp = re.sub(r"^(compressed text|compressed)\s*:\s*", "", comp, flags=re.I)
                    ow, cw = seg(r["text"]), seg(comp)
                    labels, m = align(ow, cw)
                    r.update(teacher=args.teacher, prompt_variant=args.variant, compressed=comp, words=ow, labels=labels,
                             n_orig=len(ow), n_comp=len(cw), n_matched=m,
                             keep_ratio=round(m / max(1, len(ow)), 4),
                             variation=round(1 - m / max(1, len(cw)), 4),
                             finish=o.outputs[0].finish_reason)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_out = sum(len(o.outputs[0].token_ids) for o in outs)
            print(f"[gen] batch {b//args.batch}: {len(batch)} in {time.time()-tb:.0f}s "
                  f"({n_out/(time.time()-tb):.0f} out tok/s); total {time.time()-t0:.0f}s", flush=True)

    print(f"[done] {time.time()-t0:.0f}s", flush=True)



if __name__ == "__main__":
    main()
