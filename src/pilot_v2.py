"""Pilot v2: the plain LLMLingua-2 prompt makes Qwen3.5-9B echo its input (median keep ≈ 1.0).
Compare prompt variants that give an explicit word budget. Reuses pilot v1's chunks.
Usage: python pilot_v2.py --inp /content/pilot.jsonl --out /content/pilot_v2.jsonl
"""
import argparse, json, random, re, statistics as st, time
from transformers import AutoTokenizer
from common import word_segmenter, align

RULES = ("1. You can ONLY remove unimportant words.\n2. Do not reorder the original words.\n"
         "3. Do not change the original words.\n4. Do not use abbreviations or emojis.\n"
         "5. Do not add new words or symbols.\n")
BUDGET = ("Compress the given text by deleting words, such that you can reconstruct it as close as possible "
          "to the original. Comply with the 5 conditions below:\n" + RULES +
          "The text has about {n} words. Keep only about {k} words (delete the other {d}): keep the words "
          "that carry the information (names, numbers, key terms, the main verbs) and delete filler, "
          "function words and redundancy. The text may be in any language: keep its original language and "
          "script. Output only the compressed text, nothing else.\n\nText:\n{text}\n\nCompressed text:")
EXAMPLE_IN = ("The board of directors met on Tuesday afternoon and, after a long discussion, they decided "
              "that the company will open a new office in Lisbon in March of next year.")
EXAMPLE_OUT = "board met Tuesday decided company will open new office Lisbon March next year."
SYSTEM = ("You are a precise text-compression engine. You shorten texts only by deleting words. You never "
          "rephrase, translate, reorder or add words, and you always hit the requested length.")


def build(v, text, n, k):
    u = BUDGET.format(n=n, k=k, d=n - k, text=text)
    if v == "budget":
        return [{"role": "user", "content": u}]
    if v == "budget_fewshot":
        ex = BUDGET.format(n=30, k=13, d=17, text=EXAMPLE_IN)
        return [{"role": "user", "content": ex}, {"role": "assistant", "content": EXAMPLE_OUT},
                {"role": "user", "content": u}]
    if v == "budget_system":
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}]
    raise ValueError(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/content/pilot.jsonl")
    ap.add_argument("--out", default="/content/pilot_v2.jsonl")
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--variants", default="budget,budget_fewshot,budget_system")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
    seg = word_segmenter(tok)
    samples = [json.loads(l) for l in open(args.inp)]
    rng = random.Random(0)
    jobs = []
    for s in samples:
        target = rng.choice([0.33, 0.5])
        n = len(s["text"].split()) if s["lang"] not in ("cmn_Hani", "jpn_Jpan", "zh", "ja") else len(seg(s["text"]))
        for v in args.variants.split(","):
            jobs.append({"source": s["source"], "lang": s["lang"], "text": s["text"], "variant": v,
                         "target": target, "msgs": build(v, s["text"], n, max(1, round(n * target)))})
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.teacher, quantization="fp8", max_model_len=4096, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    t = time.time()
    outs = llm.chat([j["msgs"] for j in jobs], SamplingParams(temperature=0.0, max_tokens=1024),
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    print(f"[gen] {len(jobs)} in {time.time()-t:.0f}s", flush=True)
    with open(args.out, "w") as f:
        for j, o in zip(jobs, outs):
            comp = re.sub(r"^<think>.*?</think>\s*", "", o.outputs[0].text.strip(), flags=re.S)
            comp = re.sub(r"^(compressed text|compressed)\s*:\s*", "", comp, flags=re.I)
            ow, cw = seg(j["text"]), seg(comp)
            _, m = align(ow, cw)
            j.update(compressed=comp, keep_ratio=m / max(1, len(ow)), variation=1 - m / max(1, len(cw)),
                     finish=o.outputs[0].finish_reason)
            del j["msgs"]
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
            jobs_done = True
    rows = [json.loads(l) for l in open(args.out)]
    print("variant          target  n   keep_med  keep_mad  var_med  var>0.1")
    for v in args.variants.split(","):
        for tg in (0.33, 0.5):
            rs = [r for r in rows if r["variant"] == v and r["target"] == tg]
            km = st.median(r["keep_ratio"] for r in rs)
            print(f"{v:16s} {tg:5.2f}  {len(rs):3d}  {km:.2f}      {st.median(abs(r['keep_ratio']-tg) for r in rs):.2f}"
                  f"      {st.median(r['variation'] for r in rs):.3f}   {sum(r['variation']>0.1 for r in rs):3d}")
    print("\nper-language (budget_fewshot): source keep_med var_med var>0.1")
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["variant"] == "budget_fewshot" and r["source"] == src]
        print(f"  {src:16s} {st.median(r['keep_ratio'] for r in rs):.2f} {st.median(r['variation'] for r in rs):.3f} "
              f"{sum(r['variation']>0.1 for r in rs)}")
    print("[done]")


if __name__ == "__main__":
    main()
