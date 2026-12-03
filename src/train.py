"""Training, validation, evaluation, checkpointing, and visualization utilities for SentimentScope."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from src.model import DemoGPT


def load_tokenizer(model_name: str = "bert-base-uncased"):
    """Load HuggingFace tokenizer, falling back to local cache when offline."""
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name)


def get_device(num_threads: Optional[int] = None) -> torch.device:
    """Detect CUDA device if available, otherwise configure CPU threads and return CPU device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    threads = num_threads if num_threads is not None else min(4, os.cpu_count() or 4)
    torch.set_num_threads(threads)
    return torch.device("cpu")


def initialize_bert_embeddings(
    model: DemoGPT,
    model_name: str = "bert-base-uncased",
    use_pca: bool = True,
) -> None:
    """Initialize DemoGPT token embeddings from pretrained bert-base-uncased word embeddings."""
    try:
        bert_model = AutoModel.from_pretrained(model_name, local_files_only=True)
    except Exception:
        bert_model = AutoModel.from_pretrained(model_name)
    bert_weights = bert_model.embeddings.word_embeddings.weight.data.clone()  # (vocab_size, 768)
    d_embed = model.token_embedding_layer.weight.shape[1]

    if bert_weights.shape[1] == d_embed:
        projected = bert_weights
    elif use_pca:
        # Project 768-dim embeddings onto top d_embed principal components to preserve semantic structure.
        centered = bert_weights - bert_weights.mean(dim=0, keepdim=True)
        _, _, v = torch.pca_lowrank(centered, q=d_embed, niter=4)
        projected = centered @ v
    else:
        projected = bert_weights[:, :d_embed]

    with torch.no_grad():
        vocab_n = min(model.token_embedding_layer.weight.shape[0], projected.shape[0])
        model.token_embedding_layer.weight.data[:vocab_n].copy_(projected[:vocab_n])

    del bert_model


@torch.no_grad()
def calculate_accuracy(model: nn.Module, data_loader: DataLoader, device: torch.device) -> float:
    """Compute percentage classification accuracy over a DataLoader."""
    model.eval()
    total_correct = 0
    total_samples = 0
    for input_ids, labels in data_loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        logits = model(input_ids)
        predictions = torch.argmax(logits, dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_samples += int(labels.size(0))
    return (total_correct / total_samples) * 100.0 if total_samples > 0 else 0.0


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Run full classification evaluation returning loss, accuracy, P/R/F1, ROC-AUC, and confusion matrix."""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    total_loss = 0.0
    total_samples = 0

    for input_ids, labels in data_loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        logits = model(input_ids)
        if criterion is not None:
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * int(labels.size(0))

        probs = torch.softmax(logits, dim=-1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())
        total_samples += int(labels.size(0))

    avg_loss = total_loss / total_samples if (criterion is not None and total_samples > 0) else None
    acc = accuracy_score(all_labels, all_preds) * 100.0
    precision_bin = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    recall_bin = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1_bin = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    precision_macro = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    roc_auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    return {
        "loss": float(avg_loss) if avg_loss is not None else None,
        "accuracy": float(acc),
        "precision_binary": float(precision_bin),
        "recall_binary": float(recall_bin),
        "f1_binary": float(f1_bin),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm,
        "num_samples": total_samples,
    }


def plot_training_curves(
    history: Dict[str, list],
    save_path: str | Path = "artifacts/training_curves.png",
    show_plot: bool = False,
) -> None:
    """Plot and save training/validation loss and accuracy curves."""
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    axes[0].plot(epochs, history["train_loss"], marker="o", linewidth=2, color="#2563EB", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", linewidth=2, color="#DC2626", label="Validation Loss")
    axes[0].set_title("Training & Validation Loss", fontsize=13, fontweight="bold", pad=10)
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Cross-Entropy Loss", fontsize=11)
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(frameon=True)

    axes[1].plot(epochs, history["train_acc"], marker="o", linewidth=2, color="#2563EB", label="Train Accuracy")
    axes[1].plot(epochs, history["val_acc"], marker="s", linewidth=2, color="#059669", label="Validation Accuracy")
    axes[1].set_title("Training & Validation Accuracy (%)", fontsize=13, fontweight="bold", pad=10)
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy (%)", fontsize=11)
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(save_file, dpi=150, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close(fig)
    print(f"Saved training curves to: {save_file.resolve()}")


def train_model(
    model: DemoGPT,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 6,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.05,
    checkpoint_path: str | Path = "artifacts/sentimentscope_best.pt",
    root_checkpoint_path: Optional[str | Path] = "sentimentscope_best.pt",
    grad_clip: float = 1.0,
    show_progress: bool = False,
) -> Tuple[DemoGPT, Dict[str, list], float]:
    """Train DemoGPT with AdamW + CosineAnnealingLR and save the best validation checkpoint."""
    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: Dict[str, list] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }
    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        total_correct = 0
        total_samples = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False, disable=not show_progress)
        for input_ids, labels in progress:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_size = int(labels.size(0))
            running_loss += float(loss.item()) * batch_size
            preds = torch.argmax(logits, dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = running_loss / total_samples
        train_acc = (total_correct / total_samples) * 100.0

        val_metrics = evaluate_model(model, val_loader, device, criterion=criterion)
        val_loss = float(val_metrics["loss"])
        val_acc = float(val_metrics["accuracy"])

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(float(current_lr))

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {current_lr:.2e}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_file)
            if root_checkpoint_path is not None:
                shutil.copy2(ckpt_file, Path(root_checkpoint_path))
            print(f"  -> Saved new best checkpoint ({best_val_acc:.2f}%) to {ckpt_file}")

    return model, history, best_val_acc


def save_evaluation_artifacts(
    metrics_payload: Dict[str, Any],
    output_path: str | Path = "artifacts/evaluation_metrics.json",
) -> Path:
    """Persist evaluation metrics, hyperparameters, and epoch history as JSON."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved evaluation metrics to: {out_file.resolve()}")
    return out_file
