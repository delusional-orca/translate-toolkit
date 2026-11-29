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
| Lang | Base BLEU | FT BLEU | Base chrF++ | FT chrF++ |
|------|-----------|---------|-------------|-----------|
| es | | | | |
| fr | | | | |
| it | | | | |
| de | | | | |
| hi | | | | |

(Fill from `results/metrics.jsonl`.)

## Design notes
- Five per-pair Marian models vs. one multilingual model: smaller, faster, lower RAM per request; trade-off is five checkpoints to maintain.
- Weights live on Hugging Face Hub, not in Git. Set `TRANSLATE_HUB_PREFIX=yourname/opus-mt-en-` to load your own.

## What I would improve next
Domain-specific data, LoRA, formality control, COMET evaluation, Docker image.
