"""Fine-tune a MarianMT model. Run on a GPU (Colab/Kaggle).
Usage: python scripts/train.py --lang hi --epochs 2
"""
import argparse

import torch
from datasets import load_dataset
from transformers import (DataCollatorForSeq2Seq, MarianMTModel, MarianTokenizer,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--base", default=None, help="Override base model id")
    a = ap.parse_args()

    base = a.base or f"Helsinki-NLP/opus-mt-en-{a.lang}"
    tok = MarianTokenizer.from_pretrained(base)
    model = MarianMTModel.from_pretrained(base)

    ds = load_dataset("json", data_files={
        "train": f"data/{a.lang}/train.jsonl", "validation": f"data/{a.lang}/validation.jsonl"})

    def prep(batch):
        enc = tok(batch["en"], text_target=batch[a.lang], max_length=128, truncation=True)
        return enc

    ds = ds.map(prep, batched=True, remove_columns=ds["train"].column_names)
    import math
    warmup_steps = int(0.05 * math.ceil(len(ds["train"]) / a.batch_size) * a.epochs)
    args = Seq2SeqTrainingArguments(
        output_dir=f"models/{a.lang}-ckpt",
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        learning_rate=a.lr,
        weight_decay=0.01,
        warmup_ratio=0.05,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42,
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["validation"],
                             data_collator=DataCollatorForSeq2Seq(tok, model=model), processing_class=tok)
    trainer.train()
    model.save_pretrained(f"models/{a.lang}")
    tok.save_pretrained(f"models/{a.lang}")
    print(f"Saved to models/{a.lang}. Hardware: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


if __name__ == "__main__":
    main()
