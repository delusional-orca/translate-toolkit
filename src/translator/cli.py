import argparse
import sys

from .translator import LANGUAGES, Translator


def main():
    p = argparse.ArgumentParser(description="Translate English text to es/fr/it/de/hi")
    p.add_argument("--text", help="Text to translate (reads stdin if omitted)")
    p.add_argument("--target", required=True, choices=list(LANGUAGES))
    a = p.parse_args()
    text = a.text if a.text else sys.stdin.read().strip()
    print(Translator(a.target).translate(text))


if __name__ == "__main__":
    main()
