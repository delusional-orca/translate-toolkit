"""Download OPUS-100, clean, dedupe, and save jsonl splits.
Usage: python scripts/prepare_data.py --lang hi --max-train 50000
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset


def load_pair(lang):
    for cfg in (f"en-{lang}", f"{lang}-en"):
        try:
            return load_dataset("Helsinki-NLP/opus-100", cfg)
        except Exception:
            continue
    raise RuntimeError(f"No OPUS-100 config found for {lang}")


def clean(rows, lang, limit=None):
    seen, out = set(), []
    for r in rows:
        en, tgt = r["translation"]["en"].strip(), r["translation"][lang].strip()
        if not en or not tgt:
            continue
        ratio = len(en) / max(len(tgt), 1)
        if ratio > 3 or ratio < 1 / 3 or len(en) > 400:
            continue
        if (en, tgt) in seen:
            continue
        seen.add((en, tgt))
        out.append({"en": en, lang: tgt})
        if limit and len(out) >= limit:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--max-train", type=int, default=50000)
    a = ap.parse_args()

    ds = load_pair(a.lang)
    outdir = Path("data") / a.lang
    outdir.mkdir(parents=True, exist_ok=True)
    for split, limit in (("train", a.max_train), ("validation", None), ("test", None)):
        rows = clean(ds[split].shuffle(seed=42) if split == "train" else ds[split], a.lang, limit)
        with open(outdir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{a.lang} {split}: {len(rows)} pairs")


if __name__ == "__main__":
    main()
