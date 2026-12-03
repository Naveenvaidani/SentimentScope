"""Data downloading, loading, EDA, splitting, and PyTorch Dataset utilities for SentimentScope."""

from __future__ import annotations

import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def download_and_extract_imdb(
    data_dir: str | Path = ".",
    archive_name: str = "aclImdb_v1.tar.gz",
    url: str = IMDB_URL,
) -> Path:
    """Ensure the Stanford IMDB dataset is downloaded and extracted locally."""
    data_path = Path(data_dir)
    extracted_dir = data_path / "aclImdb"
    archive_path = data_path / archive_name

    if extracted_dir.is_dir() and (extracted_dir / "train").is_dir() and (extracted_dir / "test").is_dir():
        print(f"Dataset directory already exists at: {extracted_dir.resolve()}")
        return extracted_dir

    if not archive_path.is_file():
        print(f"Downloading IMDB dataset from {url} ...")
        urllib.request.urlretrieve(url, archive_path)
        print(f"Downloaded archive to: {archive_path.resolve()} ({archive_path.stat().st_size / (1024 * 1024):.1f} MB)")
    else:
        print(f"Found local archive: {archive_path.resolve()}")

    print(f"Extracting {archive_path.name} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_path)
    print(f"Extraction complete: {extracted_dir.resolve()}")
    return extracted_dir


def load_dataset(folder: str | Path) -> pd.DataFrame:
    """Load positive and negative .txt reviews from an IMDB split folder (train or test)."""
    folder_path = Path(folder)
    records = []
    for sentiment_dir, label in (("pos", 1), ("neg", 0)):
        class_dir = folder_path / sentiment_dir
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected directory not found: {class_dir}")
        for txt_file in sorted(class_dir.glob("*.txt")):
            with open(txt_file, "r", encoding="utf-8") as f:
                records.append({"review": f.read(), "label": label})
    df = pd.DataFrame(records, columns=["review", "label"])
    return df


def load_imdb_dataframes(data_root: str | Path = "aclImdb") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test DataFrames and verify expected shapes."""
    root = Path(data_root)
    train_df = load_dataset(root / "train")
    test_df = load_dataset(root / "test")
    assert train_df.shape == (25000, 2), f"Expected (25000, 2), got {train_df.shape}"
    assert test_df.shape == (25000, 2), f"Expected (25000, 2), got {test_df.shape}"
    return train_df, test_df


def run_eda(
    train_df: pd.DataFrame,
    save_path: str | Path = "artifacts/eda_plots.png",
    show_plot: bool = False,
) -> dict:
    """Print dataset diagnostics, compute summary stats, and save EDA visualizations."""
    print("=== Train DataFrame Info ===")
    train_df.info()
    print("\n=== Train DataFrame Describe ===")
    print(train_df.describe(include="all"))

    class_counts = train_df["label"].value_counts().sort_index()
    print("\n=== Class Distribution ===")
    for label_val, count in class_counts.items():
        name = "Negative (0)" if label_val == 0 else "Positive (1)"
        print(f"  {name}: {count}")

    stats_df = train_df.copy()
    stats_df["char_length"] = stats_df["review"].str.len()
    stats_df["word_length"] = stats_df["review"].str.split().str.len()

    print("\n=== Review Length Statistics Grouped by Sentiment ===")
    grouped_stats = stats_df.groupby("label")[["char_length", "word_length"]].describe()
    print(grouped_stats)

    pos_sample = train_df[train_df["label"] == 1]["review"].iloc[0]
    neg_sample = train_df[train_df["label"] == 0]["review"].iloc[0]
    print("\n=== Sample Positive Review (label=1) ===")
    print(pos_sample[:400] + ("..." if len(pos_sample) > 400 else ""))
    print("\n=== Sample Negative Review (label=0) ===")
    print(neg_sample[:400] + ("..." if len(neg_sample) > 400 else ""))

    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Subplot 1: Class Distribution Bar Chart
    labels = ["Negative (0)", "Positive (1)"]
    counts = [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))]
    colors = ["#D95F59", "#3B82F6"]
    bars = axes[0].bar(labels, counts, color=colors, width=0.55, edgecolor="#1F2937", linewidth=0.8)
    axes[0].set_title("IMDB Training Set Sentiment Class Distribution", fontsize=13, fontweight="bold", pad=12)
    axes[0].set_xlabel("Sentiment Class", fontsize=11)
    axes[0].set_ylabel("Number of Reviews", fontsize=11)
    axes[0].set_ylim(0, max(counts) * 1.15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, count in zip(bars, counts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    # Subplot 2: Overlapping Histogram of Review Word Lengths (0 to 1000 words)
    neg_words = stats_df.loc[stats_df["label"] == 0, "word_length"].clip(upper=1000)
    pos_words = stats_df.loc[stats_df["label"] == 1, "word_length"].clip(upper=1000)
    bins = np.linspace(0, 1000, 41)
    axes[1].hist(neg_words, bins=bins, alpha=0.55, color="#D95F59", label="Negative (0)", edgecolor="white", linewidth=0.5)
    axes[1].hist(pos_words, bins=bins, alpha=0.55, color="#3B82F6", label="Positive (1)", edgecolor="white", linewidth=0.5)
    axes[1].set_title("Review Word Length Distribution by Sentiment (0–1000 Words)", fontsize=13, fontweight="bold", pad=12)
    axes[1].set_xlabel("Review Length (Words)", fontsize=11)
    axes[1].set_ylabel("Frequency", fontsize=11)
    axes[1].set_xlim(0, 1000)
    axes[1].legend(frameon=True, fontsize=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(save_file, dpi=150, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close(fig)
    print(f"\nSaved EDA plots to: {save_file.resolve()}")

    return {
        "class_counts": {int(k): int(v) for k, v in class_counts.items()},
        "mean_word_length": {
            "negative": float(stats_df.loc[stats_df["label"] == 0, "word_length"].mean()),
            "positive": float(stats_df.loc[stats_df["label"] == 1, "word_length"].mean()),
        },
        "median_word_length": {
            "negative": float(stats_df.loc[stats_df["label"] == 0, "word_length"].median()),
            "positive": float(stats_df.loc[stats_df["label"] == 1, "word_length"].median()),
        },
    }


def split_train_val(
    train_df: pd.DataFrame,
    val_ratio: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle train_df deterministically and split into train_data and val_data."""
    shuffled = train_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    split_idx = int(len(shuffled) * (1.0 - val_ratio))
    train_data = shuffled.iloc[:split_idx].reset_index(drop=True)
    val_data = shuffled.iloc[split_idx:].reset_index(drop=True)
    return train_data, val_data


class IMDBDataset(Dataset):
    """PyTorch Dataset wrapping tokenized IMDB movie reviews and integer labels."""

    def __init__(self, data: pd.DataFrame, tokenizer, max_length: int = 256) -> None:
        self.max_length = max_length
        self.labels = [int(x) for x in data["label"].tolist()]
        reviews = data["review"].tolist()

        # Batch-tokenize upfront so __getitem__ incurs zero tokenizer overhead during training.
        encodings = tokenizer(
            reviews,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.input_ids: torch.Tensor = encodings["input_ids"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.input_ids[idx], int(self.labels[idx])


def create_dataloaders(
    train_dataset: IMDBDataset,
    val_dataset: IMDBDataset,
    test_dataset: IMDBDataset,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test PyTorch DataLoaders."""
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
