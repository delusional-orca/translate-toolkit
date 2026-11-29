"""Reusable translator. Loads only the model for the requested language.

Resolution order for each language:
1. models/<lang>-ct2   (int8 CTranslate2, fastest on CPU)
2. models/<lang>       (your fine-tuned HF checkpoint)
3. HF Hub id           (default: Helsinki-NLP base model, or your own via TRANSLATE_HUB_PREFIX)
"""
import os
from pathlib import Path

LANGUAGES = {
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "de": "German",
    "hi": "Hindi",
}

MODELS_DIR = Path(os.environ.get("TRANSLATE_MODELS_DIR", "models"))
# Set to e.g. "yourname/opus-mt-en-" after pushing to the Hub: yourname/opus-mt-en-hi
HUB_PREFIX = os.environ.get("TRANSLATE_HUB_PREFIX", "Helsinki-NLP/opus-mt-en-")


class Translator:
    def __init__(self, target: str, device: str = "cpu"):
        if target not in LANGUAGES:
            raise ValueError(f"Unsupported target '{target}'. Choose from {list(LANGUAGES)}")
        self.target = target
        self.device = device
        self._load()

    def _load(self):
        from transformers import MarianMTModel, MarianTokenizer

        ct2_dir = MODELS_DIR / f"{self.target}-ct2"
        hf_dir = MODELS_DIR / self.target
        hf_source = str(hf_dir) if hf_dir.exists() else f"{HUB_PREFIX}{self.target}"

        self.tokenizer = MarianTokenizer.from_pretrained(hf_source)
        if ct2_dir.exists():
            import ctranslate2

            self.backend = "ct2"
            self.model = ctranslate2.Translator(str(ct2_dir), device=self.device)
        else:
            self.backend = "hf"
            self.model = MarianMTModel.from_pretrained(hf_source).to(self.device).eval()

    def translate(self, texts, batch_size: int = 16, beam_size: int = 4):
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            if self.backend == "ct2":
                toks = [self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(t)) for t in batch]
                res = self.model.translate_batch(toks, beam_size=beam_size)
                for r in res:
                    ids = self.tokenizer.convert_tokens_to_ids(r.hypotheses[0])
                    out.append(self.tokenizer.decode(ids, skip_special_tokens=True))
            else:
                import torch

                enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.no_grad():
                    gen = self.model.generate(**enc, num_beams=beam_size, max_new_tokens=256)
                out.extend(self.tokenizer.batch_decode(gen, skip_special_tokens=True))
        return out[0] if single else out
