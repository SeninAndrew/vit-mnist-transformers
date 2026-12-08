"""
Train a Hugging Face Transformer (Vision Transformer, ViT) on MNIST.

- Model: transformers.ViTForImageClassification, a small ViT built from a
  config (random weights), sized so it trains in minutes on a CPU.
- Data: the MNIST dataset from the Hugging Face Hub ("ylecun/mnist").
- Training: transformers.Trainer.
- Reports test accuracy BEFORE training (random weights, ~10%) and AFTER.

Run:
    pip install torch transformers datasets accelerate pillow
    python train_vit_mnist.py
"""

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    Trainer,
    TrainingArguments,
    ViTConfig,
    ViTForImageClassification,
    set_seed,
)

set_seed(42)

# ---------------------------------------------------------------- data
ds = load_dataset("ylecun/mnist")  # splits: train (60k), test (10k)

MEAN, STD = 0.1307, 0.3081  # standard MNIST normalisation


def to_tensor(batch):
    # PIL 28x28 grayscale -> float tensor [1, 28, 28], normalised
    imgs = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in batch["image"]])
    imgs = (imgs - MEAN) / STD
    batch["pixel_values"] = torch.from_numpy(imgs).unsqueeze(1)
    batch["labels"] = batch["label"]
    return batch


ds = ds.with_transform(to_tensor)
train_ds, test_ds = ds["train"], ds["test"]


def collate(examples):
    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]),
        "labels": torch.tensor([e["labels"] for e in examples]),
    }


# ---------------------------------------------------------------- model
config = ViTConfig(
    image_size=28,
    patch_size=7,            # 28/7 = 4x4 = 16 patches (+1 CLS token)
    num_channels=1,
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    intermediate_size=128,
    hidden_dropout_prob=0.0,
    attention_probs_dropout_prob=0.0,
    num_labels=10,
    id2label={i: str(i) for i in range(10)},
    label2id={str(i): i for i in range(10)},
)
model = ViTForImageClassification(config)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": float((logits.argmax(-1) == labels).mean())}


args = TrainingArguments(
    output_dir="vit-mnist-out",
    per_device_train_batch_size=128,
    per_device_eval_batch_size=512,
    num_train_epochs=3,
    learning_rate=1e-3,
    weight_decay=0.05,
    warmup_steps=140,         # ~10% of the 1,407 total steps
    lr_scheduler_type="cosine",
    logging_steps=100,
    eval_strategy="epoch",
    save_strategy="no",
    remove_unused_columns=False,  # keep "image"/"label" for our transform
    dataloader_num_workers=2,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    data_collator=collate,
    compute_metrics=compute_metrics,
)

# ---------------------------------------------------------------- before
before = trainer.evaluate()
print(f"\nBEFORE training: test accuracy = {before['eval_accuracy']:.4f}, "
      f"loss = {before['eval_loss']:.4f}\n")

# ---------------------------------------------------------------- train
trainer.train()

# ---------------------------------------------------------------- after
after = trainer.evaluate()
print("\n" + "=" * 50)
print(f"{'':10}{'accuracy':>12}{'loss':>12}")
print(f"{'before':10}{before['eval_accuracy']:>12.4f}{before['eval_loss']:>12.4f}")
print(f"{'after':10}{after['eval_accuracy']:>12.4f}{after['eval_loss']:>12.4f}")
print("=" * 50)

# A few concrete predictions from the test set
sample = [test_ds[i] for i in range(10)]
with torch.no_grad():
    batch = collate(sample)
    preds = model(pixel_values=batch["pixel_values"].to(model.device)).logits.argmax(-1).cpu()
print("true labels:", batch["labels"].tolist())
print("predicted:  ", preds.tolist())

trainer.save_model("vit-mnist-final")
