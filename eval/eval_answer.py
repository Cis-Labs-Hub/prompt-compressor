"""Eval phase B: answer every (item, method, rate) with a target LLM via vLLM.

Target LLM defaults to google/gemma-4-12B-it (independent of the Qwen teacher family
used to make our training labels, to avoid a home-field advantage).
Usage: python eval_answer.py --inp /content/eval/compressed.jsonl --out /content/eval/answers.jsonl
"""
import argparse, json, os, time
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/content/eval/compressed.jsonl")
    ap.add_argument("--out", default="/content/eval/answers.jsonl")
    ap.add_argument("--target", default="google/gemma-4-12B-it")
    ap.add_argument("--quant", default="fp8")
    ap.add_argument("--max-model-len", type=int, default=12288)
    # 0.92 leaves 3.68 GiB KV for gemma-4-12B fp8 on an L4; 12288 tokens need 3.96 GiB
    ap.add_argument("--gpu-mem", type=float, default=0.95)
    # Same model + script measured 0.95 GiB peak activation on one L4 VM and 2.02 GiB on another,
    # leaving too little KV for 12288 tokens. A fixed KV pool sidesteps the profiler (0 = auto).
    ap.add_argument("--kv-cache-gib", type=float, default=0)
    args = ap.parse_args()

    PROMPTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "longbench_dataset2prompt.json")))
    MAXLEN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "longbench_dataset2maxlen.json")))
    TYDI_PROMPT = ("Answer the question based on the given passages. The answer is a short span from the "
                   "passages, in the same language as the question. Only give me the answer and do not output "
                   "any other words.\n\n{context}\n\nQuestion: {input}\nAnswer:")

    rows = [json.loads(l) for l in open(args.inp)]
    done = set()
    if os.path.exists(args.out):
        done = {(r["task"], r["idx"], r["method"], r["rate"]) for r in map(json.loads, open(args.out))}
    rows = [r for r in rows if (r["task"], r["idx"], r["method"], r["rate"]) not in done]
    print(f"[answer] {len(rows)} to answer", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.target, quantization=(None if args.quant in ("", "none") else args.quant), max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
              **({"kv_cache_memory_bytes": int(args.kv_cache_gib * 2**30)} if args.kv_cache_gib else {}))
    tok = llm.get_tokenizer()
    msgs, sps = [], []
    for r in rows:
        if r["set"] == "longbench":
            prompt = PROMPTS[r["task"]].format(context=r["compressed"], input=r["input"])
            mx = MAXLEN[r["task"]]
        else:
            prompt = TYDI_PROMPT.format(context=r["compressed"], input=r["input"])
            mx = 32
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        budget = args.max_model_len - mx - 64
        if len(ids) > budget:  # LongBench-style middle truncation in target tokens
            ids = ids[: budget // 2] + ids[-budget // 2:]
            prompt = tok.decode(ids)
        r["prompt_tokens"] = min(len(ids), budget)
        msgs.append([{"role": "user", "content": prompt}])
        sps.append(SamplingParams(temperature=0.0, max_tokens=mx))
    t0 = time.time()
    CH = 2000
    with open(args.out, "a") as f:
        for b in range(0, len(rows), CH):
            # Qwen3.5 thinks by default and would spend the short answer budget on a "Thinking Process" trace.
            # Applied to Qwen only, so Gemma runs keep exactly the configuration they were scored with.
            kw = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen" in args.target.lower() else {}
            outs = llm.chat(msgs[b:b + CH], sps[b:b + CH], use_tqdm=False, **kw)
            for r, o in zip(rows[b:b + CH], outs):
                f.write(json.dumps({"set": r["set"], "task": r["task"], "idx": r["idx"], "lang": r["lang"],
                                    "method": r["method"], "rate": r["rate"], "pred": o.outputs[0].text,
                                    "answers": r["answers"], "all_classes": r["all_classes"],
                                    "prompt_tokens": r["prompt_tokens"],
                                    "ctx_chars": len(r["context"]), "comp_chars": len(r["compressed"]),
                                    "seconds": r["seconds"]}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[answer] {b+len(outs)}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    print("[done]", flush=True)



if __name__ == "__main__":
    main()
