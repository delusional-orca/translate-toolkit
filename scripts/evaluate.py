"""Compute BLEU and chrF++ on the held-out test set.
Usage:
  python scripts/evaluate.py --lang hi --which base
  python scripts/evaluate.py --lang hi --which finetuned
"""
import argparse
import json
from pathlib import Path

import sacrebleu
from transformers import MarianMTModel, MarianTokenizer
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--which", choices=["base", "finetuned"], required=True)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()

    src = f"Helsinki-NLP/opus-mt-en-{a.lang}" if a.which == "base" else f"models/{a.lang}"
    tok, model = MarianTokenizer.from_pretrained(src), MarianMTModel.from_pretrained(src).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    rows = [json.loads(l) for l in open(f"data/{a.lang}/test.jsonl", encoding="utf-8")][: a.n]
    srcs, refs, hyps = [r["en"] for r in rows], [r[a.lang] for r in rows], []
    for i in range(0, len(srcs), 32):
        enc = tok(srcs[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, num_beams=4, max_new_tokens=128)
        hyps += tok.batch_decode(gen, skip_special_tokens=True)

    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    result = {"lang": a.lang, "model": a.which, "n": len(rows), "bleu": round(bleu, 2), "chrf++": round(chrf, 2)}
    print(result)

    Path("results").mkdir(exist_ok=True)
    with open("results/metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    with open(f"results/samples_{a.lang}_{a.which}.txt", "w", encoding="utf-8") as f:
        for s, r, h in list(zip(srcs, refs, hyps))[:30]:
            f.write(f"EN : {s}\nREF: {r}\nHYP: {h}\n\n")


if __name__ == "__main__":
    main()
