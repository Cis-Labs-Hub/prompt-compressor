"""Pilot v3: teacher comparison with the budget_fewshot prompt.
--passes 2 re-compresses the first-pass output toward the same absolute word budget.
Usage: python pilot_v3.py --teacher cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit --quant none --tag gemma26b
"""
import argparse, json, random, re, statistics as st, time
from transformers import AutoTokenizer
from common import word_segmenter, align, build_messages, budget_words


def clean(t):
    t = re.sub(r"^<think>.*?</think>\s*", "", t.strip(), flags=re.S)
    return re.sub(r"^(compressed text|compressed)\s*:\s*", "", t, flags=re.I).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/content/pilot.jsonl")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--quant", default="none")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
    seg = word_segmenter(tok)
    samples = [json.loads(l) for l in open(args.inp)]
    rng = random.Random(0)
    for s in samples:
        s["target"] = rng.choice([0.33, 0.5])
        s["n"] = budget_words(s["text"], s["lang"], seg)
        s["k"] = max(1, round(s["n"] * s["target"]))
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.teacher, quantization=(None if args.quant == "none" else args.quant),
              max_model_len=args.max_model_len, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=1024)
    kw = {"chat_template_kwargs": {"enable_thinking": False}}
    cur = [s["text"] for s in samples]
    t = time.time(); n_out = 0
    for p in range(args.passes):
        msgs = [build_messages("budget_fewshot", c, budget_words(c, s["lang"], seg), s["k"]) for c, s in zip(cur, samples)]
        outs = llm.chat(msgs, sp, use_tqdm=False, **kw)
        cur = [clean(o.outputs[0].text) for o in outs]
        n_out += sum(len(o.outputs[0].token_ids) for o in outs)
    dt = time.time() - t
    print(f"[gen] {args.tag}: {len(samples)} x {args.passes} pass(es) in {dt:.0f}s, {n_out/dt:.0f} out tok/s", flush=True)
    rows = []
    for s, c in zip(samples, cur):
        ow, cw = seg(s["text"]), seg(c)
        _, m = align(ow, cw)
        rows.append({"source": s["source"], "lang": s["lang"], "target": s["target"], "text": s["text"],
                     "compressed": c, "keep_ratio": m / max(1, len(ow)), "variation": 1 - m / max(1, len(cw))})
    with open(f"/content/pilot_v3_{args.tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for tg in (0.33, 0.5):
        rs = [r for r in rows if r["target"] == tg]
        print(f"[{args.tag}] target {tg}: n={len(rs)} keep_med={st.median(r['keep_ratio'] for r in rs):.2f} "
              f"var_med={st.median(r['variation'] for r in rs):.3f} var>0.1={sum(r['variation']>0.1 for r in rs)}", flush=True)
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        print(f"[{args.tag}]   {src:16s} keep/target={st.median(r['keep_ratio']/r['target'] for r in rs):.2f} "
              f"var_med={st.median(r['variation'] for r in rs):.3f} var>0.1={sum(r['variation']>0.1 for r in rs)}", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
