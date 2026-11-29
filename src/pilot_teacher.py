"""Pilot: can an Apache-2.0 LLM produce usable LLMLingua-2-style compression labels?

Samples N chunks from each source, asks the teacher to compress by word deletion,
aligns output to original words, and reports compliance stats + throughput.
Usage: python pilot_teacher.py --teacher Qwen/Qwen3.5-9B --n 25 --out /content/pilot.jsonl
"""
import argparse, json, random, re, time, statistics as st
from transformers import AutoTokenizer
from common import COMPRESS_PROMPT, SOURCES, word_segmenter, align, chunk_text, iter_source

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--quant", default="fp8")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--sources", default="en_web,en_wiki,meeting_en,dialog,fw2_fra_Latn,fw2_deu_Latn,fw2_spa_Latn,fw2_por_Latn,fw2_rus_Cyrl,fw2_arb_Arab,fw2_hin_Deva,fw2_cmn_Hani,fw2_jpn_Jpan,fw2_kor_Hang")
    ap.add_argument("--out", default="/content/pilot.jsonl")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
    seg = word_segmenter(tok)
    rng = random.Random(args.seed)

    samples = []
    for src in args.sources.split(","):
        got, tried = 0, 0
        for doc, lang in iter_source(src, seed=args.seed):
            tried += 1
            if tried > args.n * 20:
                break
            c = chunk_text(doc, tok, rng)
            if c is None:
                continue
            samples.append({"source": src, "lang": lang, "text": c})
            got += 1
            if got >= args.n:
                break
        print(f"[data] {src}: {got} chunks ({time.time()-t0:.0f}s)", flush=True)

    from vllm import LLM, SamplingParams
    import vllm
    print("[vllm]", vllm.__version__, flush=True)
    t1 = time.time()
    llm = LLM(model=args.teacher, quantization=(args.quant or None), max_model_len=4096,
              gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 0, "video": 0},
              seed=args.seed)
    print(f"[vllm] load {time.time()-t1:.0f}s", flush=True)

    msgs = [[{"role": "user", "content": COMPRESS_PROMPT.format(text=s["text"])}] for s in samples]
    sp = SamplingParams(temperature=0.0, max_tokens=1024)
    t2 = time.time()
    outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    gen_s = time.time() - t2
    n_out_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    n_in_tok = sum(len(o.prompt_token_ids) for o in outs)
    print(f"[gen] {len(outs)} samples, in={n_in_tok} out={n_out_tok} tok, {gen_s:.0f}s, {n_out_tok/gen_s:.0f} out tok/s", flush=True)

    rows = []
    for s, o in zip(samples, outs):
        comp = o.outputs[0].text.strip()
        comp = re.sub(r"^<think>.*?</think>\s*", "", comp, flags=re.S)
        ow, cw = seg(s["text"]), seg(comp)
        labels, m = align(ow, cw)
        s.update(compressed=comp, n_orig=len(ow), n_comp=len(cw), n_matched=m,
                 keep_ratio=m / max(1, len(ow)), variation=1 - m / max(1, len(cw)),
                 finish=o.outputs[0].finish_reason)
        rows.append(s)

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\nsource            n  keep_med  var_med  var>0.1  comp>=orig")
    by = {}
    for r in rows:
        by.setdefault(r["source"], []).append(r)
    for k, rs in by.items():
        print(f"{k:16s} {len(rs):3d}  {st.median(r['keep_ratio'] for r in rs):.2f}     "
              f"{st.median(r['variation'] for r in rs):.3f}    {sum(r['variation']>0.1 for r in rs):3d}      "
              f"{sum(r['n_comp']>=r['n_orig'] for r in rs):3d}")
    print(f"[done] total {time.time()-t0:.0f}s")



if __name__ == "__main__":
    main()
