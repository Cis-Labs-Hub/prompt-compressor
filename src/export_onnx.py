"""Export the compressor to ONNX (fp32 + dynamic int8) in the transformers.js / optimum layout
(onnx/model.onnx, onnx/model_quantized.onnx) and check parity against PyTorch.
Usage: python export_onnx.py --model /content/prompt-compressor-bert-base-multilingual-cased --out /content/onnx
"""
import argparse, json, os, subprocess, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="/content/onnx")
    args = ap.parse_args()
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"], check=True)
    import numpy as np, torch, onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from transformers import AutoTokenizer, AutoModelForTokenClassification

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).eval()
    enc = tok(["Hello world, this is a test of the export.", "Ceci est un test."], padding=True, return_tensors="pt")
    # XLM-R tokenizers return no token_type_ids; export only the inputs the tokenizer produces.
    names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    if n_bytes > 1.9e9:  # protobuf 2 GB limit: would need external-data export, not wired up yet
        sys.exit(f"model is {n_bytes/1e9:.2f} GB in fp32; external-data ONNX export is not implemented")
    fp32 = os.path.join(args.out, "model.onnx")
    torch.onnx.export(model, tuple(enc[k] for k in names), fp32,
                      input_names=names, output_names=["logits"],
                      dynamic_axes={k: {0: "batch", 1: "seq"} for k in names + ["logits"]},
                      opset_version=17, dynamo=False)
    q8 = os.path.join(args.out, "model_quantized.onnx")
    quantize_dynamic(fp32, q8, weight_type=QuantType.QInt8, per_channel=True)  # per-channel: 97.5% word agreement vs fp32 (per-tensor 93.5%)

    texts = ["The quarterly report shows revenue grew 12% while costs fell, driven by lower energy prices.",
             "東京で開かれた会議では、来年度の予算について議論されました。",
             "Der Ausschuss hat beschlossen, das Budget im nächsten Jahr zu erhöhen."]
    e = tok(texts, padding=True, return_tensors="pt")
    with torch.inference_mode():
        ref = torch.softmax(model(**e).logits, -1)[..., 1].numpy()
    feeds = {k: e[k].numpy() for k in names}
    report = {}
    for name, path in [("fp32", fp32), ("int8", q8)]:
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        t = time.time(); logits = s.run(["logits"], feeds)[0]; dt = time.time() - t
        p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
        m = e["attention_mask"].numpy().astype(bool)
        diff = np.abs(p[..., 1] - ref)[m]
        # rank agreement: fraction of tokens on the same side of the median keep-prob
        agree = float(((p[..., 1][m] > np.median(ref[m])) == (ref[m] > np.median(ref[m]))).mean())
        report[name] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                        "median_split_agreement": agree, "mb": round(os.path.getsize(path) / 1e6, 1),
                        "cpu_ms_batch3": round(dt * 1000, 1)}
    json.dump(report, open(os.path.join(args.out, "parity.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
