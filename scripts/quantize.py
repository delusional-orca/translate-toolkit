"""Convert a fine-tuned model to int8 CTranslate2 for fast CPU inference.
Usage: python scripts/quantize.py --lang hi
"""
import argparse

from ctranslate2.converters import TransformersConverter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    a = ap.parse_args()
    TransformersConverter(f"models/{a.lang}").convert(f"models/{a.lang}-ct2", quantization="int8", force=True)
    print(f"Wrote models/{a.lang}-ct2")


if __name__ == "__main__":
    main()
