"""Package teacher labels as a Hub-ready Parquet dataset (runs on the VM, not locally).
Adds `qc_pass` (same filter as train.py) and `split` (same md5 hash split as train.py).
Usage: python package_dataset.py --inp /content/labels/labels.jsonl --out /content/dataset
"""
import argparse, hashlib, json, os
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/content/labels/labels.jsonl")
    ap.add_argument("--out", default="/content/dataset")
    ap.add_argument("--max-var", type=float, default=0.10)
    ap.add_argument("--val-frac", type=float, default=0.03)
    args = ap.parse_args()
    import pandas as pd
    rows = [json.loads(l) for l in open(args.inp)]
    for r in rows:
        r["qc_pass"] = bool(r.get("finish") == "stop" and r["variation"] <= args.max_var
                            and 0.08 <= r["keep_ratio"] <= 0.92 and r["n_orig"] >= 30)
        v = int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 1000 < args.val_frac * 1000
        r["split"] = "validation" if v else "train"
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(args.out, "data"), exist_ok=True)
    for sp in ["train", "validation"]:
        df[df.split == sp].drop(columns=["split"]).to_parquet(
            os.path.join(args.out, "data", f"{sp}-00000-of-00001.parquet"), index=False)
    stats = {"rows": len(df), "qc_pass": int(df.qc_pass.sum()),
             "by_source": df.groupby("source").agg(n=("id", "size"), qc_pass=("qc_pass", "sum"),
                                                   keep_ratio=("keep_ratio", "mean"),
                                                   variation=("variation", "median")).round(3).reset_index().to_dict("records"),
             "licenses": dict(Counter(df.license)), "splits": dict(Counter(df.split)),
             "src_license": df.groupby("source")["license"].first().to_dict()}
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=1, default=int)
    print(json.dumps({k: stats[k] for k in ["rows", "qc_pass", "splits"]}))


if __name__ == "__main__":
    main()
