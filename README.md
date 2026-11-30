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
|------|-----------|---------|-------------|-----------|
| Lang | Base BLEU | FT BLEU | Change | Base chrF++ | FT chrF++ | Change |
|------|-----------|---------|--------|-------------|-----------|--------|
| es | 42.08 | 41.95 | -0.13 | 61.89 | 61.83 | -0.06 |
| fr | 40.18 | 40.65 | +0.47 | 60.35 | 60.27 | -0.08 |
| it | 34.23 | 34.51 | +0.28 | 55.26 | 55.31 | +0.05 |
| de | 31.57 | 34.17 | +2.6 | 52.07 | 53.34 | +1.27 |
| hi | 47.19 | 45.9 | -1.29 | 58.93 | 57.75 | -1.18 |

(Fill from `results/metrics.jsonl`.)

## Design notes
- Five per-pair Marian models vs. one multilingual model: smaller, faster, lower RAM per request; trade-off is five checkpoints to maintain.
- Weights live on Hugging Face Hub, not in Git. Set `TRANSLATE_HUB_PREFIX=yourname/opus-mt-en-` to load your own.

## What I would improve next
Domain-specific data, LoRA, formality control, COMET evaluation, Docker image.
