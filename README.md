# Translate Toolkit: English → Spanish, French, Italian, German, Hindi

A lightweight, CPU-friendly translation toolkit built on pretrained MarianMT models
(Helsinki-NLP/opus-mt-en-XX, ~75M parameters each). Only the model for the requested
language is loaded. Includes a CLI, a Python API, a Gradio demo, and a reproducible
fine-tuning and evaluation pipeline.

> **Note:** by default the tool downloads and uses the original pretrained Helsinki-NLP
> models. My fine-tuned models are not published; the experiment is documented below.

## Install
```bash
pip install git+https://github.com/delusional-orca/translate-toolkit.git
translate --text "How are you today?" --target hi
```

Or from source:
```bash
git clone https://github.com/delusional-orca/translate-toolkit.git
cd translate-toolkit
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python app.py                    # Gradio demo at http://127.0.0.1:7860
```

The first use of each language downloads its model (~300 MB) once; after that it works offline.
Supported targets: `es`, `fr`, `it`, `de`, `hi`.

## Python API
```python
from translator import Translator
print(Translator("fr").translate("Good morning!"))
```

## Reproduce the fine-tuning experiment (GPU: Colab/Kaggle)
```bash
pip install -e ".[train]"
bash scripts/run_all.sh
```
Steps per language: prepare data (OPUS-100, cleaned and deduplicated) → baseline eval →
fine-tune → fine-tuned eval. `scripts/quantize.py` can optionally convert a fine-tuned
model to int8 CTranslate2 (not benchmarked yet).

## Results

Each model is the pretrained Helsinki-NLP/opus-mt-en-XX checkpoint, fine-tuned for 1 epoch
(lr 1e-5) on 50,000 cleaned OPUS-100 sentence pairs, and compared against the untouched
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
- Fine-tuning did not clearly improve most languages. Spanish, French and Italian are
  essentially unchanged and Hindi is slightly worse.
- German shows the largest gain (+2.6 BLEU, +1.3 chrF++) and also had the lowest baseline.
  However, the German test set contains at least one pair where the source text is already
  German and identical to the reference, so part of the gain may come from copying text
  rather than better translation. I have not yet measured how much.
- The pretrained models were probably already trained on OPUS data, so fine-tuning on
  OPUS-100 may add little. I did not verify the overlap.
- Learning rate mattered. An earlier Hindi run (lr 5e-5, 2 epochs) dropped BLEU from 47.19
  to 38.06, so I used lr 1e-5 and 1 epoch for all languages.

### Error analysis
Examples from the first one or two test sentences per language. These are anecdotes, not
statistics.

- **Noisy references (Hindi).** The long Hindi example is a religious passage. Both models
  produce a formal translation that differs from the reference's wording, so BLEU penalizes
  it even though the meaning is close. Base and fine-tuned outputs were identical.
- **Literal translation (Hindi).** "Give shots of injections or pills" is rendered close to
  word for word (इंजेक्शन ... के शॉट), while the reference uses the idiom "सुई लगाओ".
- **Formality and meaning (French).** Both models use informal "tu" where the reference uses
  "vous", and translate "kissing him" as "pour l'embrasser" (to kiss him).
- **Grammatical gender (French, Italian).** The base French model wrote "la jeune artiste"
  and "le malice" (the artist is male; "malice" is feminine). Fine-tuning fixed "le jeune
  artiste" but also changed "mischief" to "le mal" (evil). In Italian, "public servant" is
  gender-neutral in the source, the reference uses the feminine "dipendente pubblica", and
  both models chose the masculine.
- **Fine-tuning can drift in meaning (Italian).** The base model wrote "funzionario
  pubblico"; the fine-tuned one wrote the more literal "servitore pubblico".
- **Names and subtitle noise (Spanish).** "juvie" was translated as a word ("reformar" /
  "reformatorio") instead of kept as a name, and the
