"""Eval phase A: build eval sets and compress their contexts with each method.

Eval sets (all evaluation-only, never trained on; our training pool was
decontaminated against these contexts by 13-gram overlap):
  - LongBench (THUDM/LongBench, MIT): multifieldqa_en, qasper, hotpotqa, 2wikimqa,
    musique, qmsum, triviaqa (en) + multifieldqa_zh, dureader (zh).
  - TyDi-RAG: TyDi QA GoldP validation (apache-2.0), 9 languages (GoldP has no Japanese or Thai); each question's
    gold passage is shuffled among 7 same-language distractor passages.
Contexts are first middle-truncated to --max-ctx-words words so every method sees
the same input. Methods: random word drop, LLMLingua-2 compressors via the
`llmlingua` library (also validates drop-in compatibility).
Usage: python eval_compress.py --methods random,ms-mbert,ms-xlmr --rates 0.5,0.33 --out /content/eval/compressed.jsonl
"""
import argparse, json, os, random, time, zipfile
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="random,ms-mbert,ms-xlmr")
    ap.add_argument("--ours", default="", help="path or repo id of our compressor (method name 'ours')")
    ap.add_argument("--rates", default="0.5,0.33")
    ap.add_argument("--n-per-task", type=int, default=100)
    ap.add_argument("--n-per-lang", type=int, default=60)
    ap.add_argument("--max-ctx-words", type=int, default=6000)
    ap.add_argument("--out", default="/content/eval/compressed.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-original", action="store_true", help="skip writing uncompressed rows")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    LB_TASKS = ["multifieldqa_en", "qasper", "hotpotqa", "2wikimqa", "musique", "qmsum",
                "triviaqa", "multifieldqa_zh", "dureader"]
    ZH = {"multifieldqa_zh", "dureader"}
    TYDI_LANGS = ["arabic", "bengali", "english", "finnish", "indonesian",
                  "korean", "russian", "swahili", "telugu"]
    METHODS = {"ms-mbert": "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
               "ms-xlmr": "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"}
    if args.ours:
        METHODS["ours"] = args.ours


    def mid_truncate(text, n, zh=False):
        if zh:  # characters for Chinese
            return text if len(text) <= 2 * n else text[: n] + text[-n:]
        w = text.split(" ")
        return text if len(w) <= n else " ".join(w[: n // 2] + w[-n // 2:])


    def build_sets():
        from huggingface_hub import hf_hub_download
        import pandas as pd
        rng = random.Random(args.seed)
        items = []
        zp = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
        with zipfile.ZipFile(zp) as z:
            names = {os.path.basename(n)[:-6]: n for n in z.namelist() if n.endswith(".jsonl")}
            for t in LB_TASKS:
                rows = [json.loads(l) for l in z.open(names[t])]
                rng.shuffle(rows)
                for i, r in enumerate(rows[: args.n_per_task]):
                    items.append({"set": "longbench", "task": t, "idx": i, "lang": "zh" if t in ZH else "en",
                                  "context": mid_truncate(r["context"], args.max_ctx_words, t in ZH),
                                  "input": r["input"], "answers": r["answers"],
                                  "all_classes": r.get("all_classes")})
        p = hf_hub_download("google-research-datasets/tydiqa", "secondary_task/validation-00000-of-00001.parquet",
                            repo_type="dataset")
        df = pd.read_parquet(p)
        df["lang"] = df["id"].str.split("-").str[0]
        for lang in TYDI_LANGS:
            sub = df[df["lang"] == lang].drop_duplicates("context").reset_index(drop=True)
            idx = list(range(len(sub)))
            rng.shuffle(idx)
            for i, j in enumerate(idx[: args.n_per_lang]):
                r = sub.iloc[j]
                others = [k for k in idx if k != j]
                dis = rng.sample(others, 7)
                passages = [r["context"]] + [sub.iloc[k]["context"] for k in dis]
                order = list(range(8)); rng.shuffle(order)
                ctx = "\n\n".join(f"Passage {n+1}:\n{passages[o]}" for n, o in enumerate(order))
                items.append({"set": "tydi_rag", "task": f"tydi_{lang}", "idx": i, "lang": lang,
                              "context": ctx, "input": r["question"],
                              "answers": list(r["answers"]["text"]), "all_classes": None})
        return items


    def random_drop(text, rate, rng):
        w = text.split(" ")
        k = max(1, int(round(len(w) * rate)))
        keep = sorted(rng.sample(range(len(w)), k))
        return " ".join(w[i] for i in keep)


    t0 = time.time()
    items = build_sets()
    print(f"[sets] {len(items)} items ({time.time()-t0:.0f}s)", flush=True)
    rates = [float(x) for x in args.rates.split(",")]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l); done.add((r["method"], r["rate"]))
    fout = open(args.out, "a")
    if ("original", 1.0) not in done and not args.no_original:
        for it in items:
            fout.write(json.dumps({**it, "method": "original", "rate": 1.0, "compressed": it["context"],
                                   "seconds": 0.0}, ensure_ascii=False) + "\n")
    for m in args.methods.split(","):
        if m == "random":
            for r in rates:
                if (m, r) in done:
                    continue
                rng = random.Random(args.seed)
                for it in items:
                    fout.write(json.dumps({**it, "method": m, "rate": r,
                                           "compressed": random_drop(it["context"], r, rng), "seconds": 0.0},
                                          ensure_ascii=False) + "\n")
            continue
        from llmlingua import PromptCompressor
        pc = PromptCompressor(model_name=METHODS[m], use_llmlingua2=True, device_map="cuda")
        for r in rates:
            if (m, r) in done:
                continue
            tm = time.time()
            for it in items:
                ts = time.time()
                res = pc.compress_prompt(it["context"], rate=r, force_tokens=["\n", "?"])
                torch.cuda.synchronize()
                fout.write(json.dumps({**it, "method": m, "rate": r, "compressed": res["compressed_prompt"],
                                       "seconds": round(time.time() - ts, 4)}, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[compress] {m} rate={r}: {time.time()-tm:.0f}s", flush=True)
        del pc; torch.cuda.empty_cache()
    fout.close()
    print(f"[done] {time.time()-t0:.0f}s", flush=True)



if __name__ == "__main__":
    main()
