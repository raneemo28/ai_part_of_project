"""
finetune_bert.py

Multi-task fine-tuning of an English BERT checkpoint on the
mental_health_combined_ALL_ar_labels_verified.csv dataset.

Two heads on top of the shared BERT encoder:
  1. Classification head -> 7-way emotion label (new_label)
  2. Regression head     -> continuous score in [-1.0, +1.0]

Trained jointly with a weighted sum of CrossEntropyLoss + MSELoss.
"""

import os
import json
import argparse
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    get_linear_schedule_with_warmup,
)

LABELS = ["Suicidal", "Depressed", "Anxious", "Disappointed", "Neutral", "Happy"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(data_path):
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    
    # EXPLICITLY keep only the English text, English label, and score.
    cols_to_keep = ["text", "new_label", "score"]
    df = df[cols_to_keep].copy()
    
    df = df.dropna(subset=["text", "new_label", "score"])
    df = df[df["text"].astype(str).str.strip().str.len() > 0]
    df = df[df["new_label"].isin(LABELS)].reset_index(drop=True)
    df["score"] = df["score"].astype(float)

    print(f"Total usable English rows: {len(df)}")
    return df


class EmotionDataset(Dataset):
    def __init__(self, texts, labels, scores, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.scores = scores
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        item["score"] = torch.tensor(self.scores[idx], dtype=torch.float)
        return item


class MultiTaskModel(nn.Module):
    """Shared BERT encoder + classification head + regression head."""

    def __init__(self, model_dir, num_labels, dropout=0.2):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_dir)
        self.encoder = AutoModel.from_pretrained(model_dir, config=self.config)
        hidden_size = self.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)

        # Prefer pooler_output if the checkpoint has one, else mean-pool last hidden state.
        if getattr(outputs, "pooler_output", None) is not None:
            pooled = outputs.pooler_output
        else:
            last_hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        # regressor output is in [-1, 1] via tanh-friendly scaling at the final layer
        score_pred = torch.tanh(self.regressor(pooled)).squeeze(-1)
        return logits, score_pred


def compute_class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0  # avoid div-by-zero for absent classes in a split
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float)


def run_epoch(model, loader, optimizer, scheduler, device, cls_loss_fn, reg_loss_fn,
              lambda_reg, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_score_preds, all_scores = [], [], [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            token_type_ids = token_type_ids.to(device) if token_type_ids is not None else None
            labels = batch["labels"].to(device)
            scores = batch["score"].to(device)

            logits, score_pred = model(input_ids, attention_mask, token_type_ids)
            loss_cls = cls_loss_fn(logits, labels)
            loss_reg = reg_loss_fn(score_pred, scores)
            loss = loss_cls + lambda_reg * loss_reg

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            total_loss += loss.item() * len(labels)
            all_preds.extend(logits.argmax(dim=-1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_score_preds.extend(score_pred.detach().cpu().numpy())
            all_scores.extend(scores.cpu().numpy())

    n = len(all_labels)
    metrics = {
        "loss": total_loss / n,
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "score_mae": mean_absolute_error(all_scores, all_score_preds),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--model_dir", type=str, required=True,
                         help="Local dir with config.json/model.safetensors/tokenizer files")
    parser.add_argument("--output_dir", type=str, default="./bert_finetuned")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_reg", type=float, default=1.0,
                         help="Weight of the regression loss relative to classification loss")
    parser.add_argument("--val_size", type=float, default=0.1,
                         help="Fraction of all data held out for validation (used during training)")
    parser.add_argument("--test_size", type=float, default=0.1,
                         help="Fraction of all data held out for final test evaluation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = load_data(args.data_path)

    labels_encoded = df["new_label"].map(LABEL2ID).values
    train_val_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=labels_encoded,
    )
    train_val_labels = train_val_df["new_label"].map(LABEL2ID).values
    relative_val_size = args.val_size / (1 - args.test_size)
    train_df, val_df = train_test_split(
        train_val_df, test_size=relative_val_size, random_state=args.seed,
        stratify=train_val_labels,
    )
    print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    def to_dataset(df):
        y = df["new_label"].map(LABEL2ID).values
        return EmotionDataset(
            texts=df["text"].tolist(),
            labels=y,
            scores=df["score"].tolist(),
            tokenizer=tokenizer,
            max_length=args.max_length,
        )

    train_ds = to_dataset(train_df)
    val_ds = to_dataset(val_df)
    test_ds = to_dataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = MultiTaskModel(args.model_dir, num_labels=len(LABELS)).to(device)

    class_weights = compute_class_weights(train_df["new_label"].map(LABEL2ID).values,
                                           len(LABELS)).to(device)
    cls_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    reg_loss_fn = nn.MSELoss()

    # UPDATED: Added weight_decay to help prevent overfitting
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    
    # UPDATED: Early stopping variables
    patience = 2  # Stop if no improvement for 2 consecutive epochs
    patience_counter = 0
    
    os.makedirs(args.output_dir, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, scheduler, device,
                                   cls_loss_fn, reg_loss_fn, args.lambda_reg, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, scheduler, device,
                                 cls_loss_fn, reg_loss_fn, args.lambda_reg, train=False)

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  train: {train_metrics}")
        print(f"  val:   {val_metrics}")
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            patience_counter = 0  # Reset counter on improvement
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
            tokenizer.save_pretrained(args.output_dir)
            model.config.save_pretrained(args.output_dir)
            print(f"  -> new best (macro_f1={best_val_f1:.4f}), checkpoint saved")
        else:
            patience_counter += 1
            print(f"  -> No improvement. Patience: {patience_counter}/{patience}")
            
        # UPDATED: Check if early stopping should be triggered
        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    # Final evaluation on the held-out test set
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pt")))
    test_metrics = run_epoch(model, test_loader, optimizer, scheduler, device,
                              cls_loss_fn, reg_loss_fn, args.lambda_reg, train=False)
    print(f"\nTest set evaluation: {test_metrics}")
    history.append({"test_eval": test_metrics})

    with open(os.path.join(args.output_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(args.output_dir, "label_map.json"), "w") as f:
        json.dump(ID2LABEL, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Best model + tokenizer + history saved to {args.output_dir}")


if __name__ == "__main__":
    main()