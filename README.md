# Translate Toolkit: English → Spanish, French, Italian, German, Hindi

Lightweight, CPU-friendly translation toolkit. Fine-tuned MarianMT models (~75M params each), int8-quantized with CTranslate2. Only the model for the requested language is loaded.

## Quick start (VS Code)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
translate --text "How are you today?" --target hi
python app.py                    # Gradio demo at http://127.0.0.1:7860
```

## Python API
```python
from translator import Translator
print(Translator("fr").translate("Good morning!"))
```

## Reproduce training (GPU: Colab/Kaggle)
```bash
pip install -e ".[train]"
bash scripts/run_all.sh
```
Steps per language: prepare data (OPUS-100, cleaned and deduplicated) → baseline eval → fine-tune → fine-tuned eval → int8 quantize.

## Results

Each model is the pretrained Helsinki-NLP/opus-mt-en-XX checkpoint, fine-tuned for 1 epoch
(lr 1e-5) on 50,000 cleaned OPUS-100 sentence pairs, and scored against the untouched
pretrained model on the first 1,000 sentences of the OPUS-100 test split (BLEU and chrF++
via sacrebleu).

| Lang | Base BLEU | FT BLEU | Change | Base chrF++ | FT chrF++ | Change |
|------|-----------|---------|--------|-------------|-----------|--------|
| es | 42.08 | 41.95 | -0.13 | 61.89 | 61.83 | -0.06 |
| fr | 40.18 | 40.65 | +0.47 | 60.35 | 60.27 | -0.08 |
| it | 34.23 | 34.51 | +0.28 | 55.26 | 55.31 | +0.05 |
| de | 31.57 | 34.17 | +2.60 | 52.07 | 53.34 | +1.27 |
| hi | 47.19 | 45.90 | -1.29 | 58.93 | 57.75 | -1.18 |

### Findings
- German is the only language with a clear improvement (+2.6 BLEU, +1.3 chrF++). It also
  had the lowest baseline, so it may have had the most room to improve (not tested).
- Spanish, French and Italian are essentially unchanged, and Hindi is slightly worse.
- The pretrained models were likely already trained on OPUS data, so fine-tuning on
  OPUS-100 may add little. I did not verify the overlap.
- Learning rate mattered. An earlier Hindi run with lr 5e-5 and 2 epochs dropped BLEU
  from 47.19 to 38.06, so I switched to 1e-5 and 1 epoch for all languages.

### Limitations
- One run per language, no repeated seeds, and no significance testing.
- The test set comes from the same source as the training data, so the German gain may
  not carry over to other kinds of text.

### What I would try next
- Paired bootstrap significance tests.
- A cleaner benchmark such as FLORES+.
- Fine-tuning on a narrow domain where the base model is weak.
