"""Eval phase C: score answers. LongBench tasks use the official LongBench metrics
(longbench_metrics.py, MIT). TyDi-RAG uses max-over-answers token F1 (character F1 for
ja/ko-free-spacing langs is not needed: TyDi ja is scored at character level) and
answer-containment ("hit": a gold answer appears in the prediction after normalization).
Usage: python eval_score.py --inp answers.jsonl --out scores.json
"""
import argparse, json, re, string
from collections import defaultdict, Counter
from longbench_metrics import (qa_f1_score, qa_f1_zh_score, rouge_score, rouge_zh_score,
                               classification_score, normalize_answer)

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="answers.jsonl")
ap.add_argument("--out", default="scores.json")
args = ap.parse_args()

LB_METRIC = {"multifieldqa_en": qa_f1_score, "qasper": qa_f1_score, "hotpotqa": qa_f1_score,
             "2wikimqa": qa_f1_score, "musique": qa_f1_score, "qmsum": rouge_score,
             "triviaqa": qa_f1_score, "multifieldqa_zh": qa_f1_zh_score, "dureader": rouge_zh_score}


def norm_ml(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation) and not ch in "。、「」『』，．・！？：；（）")
    return " ".join(s.split())


def f1(pred_toks, gold_toks):
    c = Counter(pred_toks) & Counter(gold_toks); ns = sum(c.values())
    if ns == 0:
        return 0.0
    p, r = ns / len(pred_toks), ns / len(gold_toks)
    return 2 * p * r / (p + r)


def tydi_scores(pred, golds, lang):
    pred = pred.strip().split("\n")[0]
    best_f1, hit = 0.0, 0.0
    for g in golds:
        pn, gn = norm_ml(pred), norm_ml(g)
        if lang == "japanese":  # no spaces: character-level F1
            best_f1 = max(best_f1, f1(list(pn.replace(" ", "")), list(gn.replace(" ", ""))))
        else:
            best_f1 = max(best_f1, f1(pn.split(), gn.split()))
        if gn and gn in pn:
            hit = 1.0
    return best_f1, hit


agg = defaultdict(list)
comp = defaultdict(list)
for r in map(json.loads, open(args.inp)):
    key = (r["task"], r["method"], r["rate"])
    if r["set"] == "longbench":
        pred = r["pred"]
        if r["task"] == "triviaqa":
            pred = pred.lstrip("\n").split("\n")[0]
        s = max(LB_METRIC[r["task"]](pred, g, all_classes=r["all_classes"]) for g in r["answers"])
        agg[key].append(100 * s)
    else:
        f, h = tydi_scores(r["pred"], r["answers"], r["lang"])
        agg[key].append(100 * f)
        agg[(r["task"] + ":hit", r["method"], r["rate"])].append(100 * h)
    comp[(r["task"], r["method"], r["rate"])].append(r["comp_chars"] / max(1, r["ctx_chars"]))

out = {}
for (task, m, rate), v in sorted(agg.items()):
    out.setdefault(task, {})[f"{m}@{rate}"] = round(sum(v) / len(v), 2)
ratios = {f"{t}|{m}@{r}": round(sum(v) / len(v), 3) for (t, m, r), v in comp.items()}
json.dump({"scores": out, "char_ratio": ratios}, open(args.out, "w"), indent=1, ensure_ascii=False)
methods = sorted({k for t in out.values() for k in t})
print("task".ljust(20) + "".join(m[:14].rjust(15) for m in methods))
for t, d in out.items():
    print(t.ljust(20) + "".join(f"{d.get(m, float('nan')):15.1f}" for m in methods))
