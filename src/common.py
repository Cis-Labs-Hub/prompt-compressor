"""Shared helpers for the Cis Labs prompt-compressor data pipeline.

- Source samplers (permissively licensed corpora only; see PROVENANCE in README).
- Chunking to <= N mBERT tokens.
- The LLMLingua-2-style word-deletion compression prompt (Pan et al., 2024),
  extended with an instruction to keep the original language.
- Word segmentation identical to how llmlingua merges mBERT word-pieces into
  words at inference (BertNormalizer + BertPreTokenizer), and in-order
  alignment of the teacher's compressed text back to original words.
"""
import difflib
import random
import re

COMPRESS_PROMPT = (
    "Compress the given text to short expressions, such that you can reconstruct it "
    "as close as possible to the original. Unlike the usual text compression, I need "
    "you to comply with the 5 conditions below:\n"
    "1. You can ONLY remove unimportant words.\n"
    "2. Do not reorder the original words.\n"
    "3. Do not change the original words.\n"
    "4. Do not use abbreviations or emojis.\n"
    "5. Do not add new words or symbols.\n"
    "Compress the origin aggressively by removing words only. Compress the origin as "
    "short as you can, while retaining as much information as possible. The text may "
    "be in any language: keep it in its original language and script. Output only the "
    "compressed text.\n"
    "If you understand, please compress the following text:\n{text}\n"
    "The compressed text is:"
)

# Source registry: name -> (hf dataset id, config, license string recorded in provenance)
SOURCES = {
    "en_web":     ("HuggingFaceFW/fineweb-edu", "sample-10BT", "odc-by-1.0"),
    "en_wiki":    ("wikimedia/wikipedia", "20231101.en", "cc-by-sa-3.0"),
    "meeting_en": ("pszemraj/qmsum-cleaned", "default", "QMSum MIT; AMI/ICSI cc-by-4.0; parliament OGL"),
    "dialog":     ("OpenAssistant/oasst2", None, "apache-2.0"),
}
FW2_LANGS = ["fra_Latn", "deu_Latn", "spa_Latn", "por_Latn", "ita_Latn", "nld_Latn",
             "pol_Latn", "rus_Cyrl", "ukr_Cyrl", "tur_Latn", "arb_Arab", "hin_Deva",
             "cmn_Hani", "jpn_Jpan", "kor_Hang", "vie_Latn", "ind_Latn"]
for _l in FW2_LANGS:
    SOURCES[f"fw2_{_l}"] = ("HuggingFaceFW/fineweb-2", _l, "odc-by-1.0")


def word_segmenter(tok):
    """Return f(text)->list[str] matching llmlingua's mBERT word merging."""
    norm = tok.backend_tokenizer.normalizer
    pre = tok.backend_tokenizer.pre_tokenizer

    def seg(text):
        return [w for w, _ in pre.pre_tokenize_str(norm.normalize_str(text))]
    return seg


def align(orig_words, comp_words):
    """In-order alignment. Returns (labels over orig words, n_matched)."""
    sm = difflib.SequenceMatcher(None, orig_words, comp_words, autojunk=False)
    labels = [0] * len(orig_words)
    matched = 0
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            labels[a + k] = 1
        matched += size
    return labels, matched


def chunk_text(text, tok, rng, min_tok=150, max_tok=450):
    """Take one chunk of whole paragraphs/sentences from a random offset of a document."""
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    if not paras:
        return None
    target = rng.randint(min_tok, max_tok)
    start = rng.randint(0, max(0, len(paras) - 1)) if len(paras) > 3 else 0
    out, n = [], 0
    for p in paras[start:]:
        t = len(tok(p, add_special_tokens=False)["input_ids"])
        if n + t > max_tok:
            if not out:  # single very long paragraph: cut by sentences
                sents = re.split(r"(?<=[.!?。！？])\s*", p)
                for s in sents:
                    ts = len(tok(s, add_special_tokens=False)["input_ids"])
                    if n + ts > max_tok:
                        break
                    out.append(s); n += ts
            break
        out.append(p); n += t
        if n >= target:
            break
    if n < 60:
        return None
    return "\n".join(out)


def iter_source(name, seed=0, split="train"):
    """Yield raw documents (str) from a registered source, streaming where possible."""
    from datasets import load_dataset
    ds_id, cfg, _ = SOURCES[name]
    if name == "dialog":
        ds = load_dataset(ds_id, split=split)
        rows = [r for r in ds if not r["deleted"] and r["review_result"] is not False]
        by_parent = {}
        roots = []
        for r in rows:
            if r["parent_id"] is None:
                roots.append(r)
            else:
                by_parent.setdefault(r["parent_id"], []).append(r)
        rng = random.Random(seed)
        rng.shuffle(roots)
        for root in roots:
            turns, cur = [], root
            while cur is not None:
                role = "User" if cur["role"] == "prompter" else "Assistant"
                turns.append(f"{role}: {cur['text'].strip()}")
                kids = by_parent.get(cur["message_id"], [])
                kids = sorted(kids, key=lambda k: (k["rank"] if k["rank"] is not None else 99))
                cur = kids[0] if kids else None
            if len(turns) >= 2:
                yield "\n".join(turns), root["lang"]
        return
    if name == "meeting_en":
        ds = load_dataset(ds_id, cfg, split=split)
        seen = set()
        for r in ds:
            mid = r["id"]
            if mid in seen:
                continue
            seen.add(mid)
            body = r["input"].split("\n", 1)[1] if "\n" in r["input"] else r["input"]
            body = re.sub(r"\{(vocalsound|disfmarker|gap|pause|nonvocalsound|comment)\}", "", body)
            yield body, "en"
        return
    ds = load_dataset(ds_id, cfg, split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    lang = "en" if name.startswith("en_") else cfg
    for r in ds:
        yield r["text"], lang
