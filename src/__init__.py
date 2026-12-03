"""SentimentScope: Custom PyTorch Transformer for IMDB Sentiment Classification."""

from src.data import IMDBDataset, create_dataloaders, download_and_extract_imdb, load_dataset, run_eda, split_train_val
from src.inference import SentimentPredictor
from src.model import AttentionHead, Block, DemoGPT, FeedForward, MultiHeadAttention
from src.train import calculate_accuracy, evaluate_model, train_model

__all__ = [
    "AttentionHead",
    "Block",
    "DemoGPT",
    "FeedForward",
    "IMDBDataset",
    "MultiHeadAttention",
    "SentimentPredictor",
    "calculate_accuracy",
    "create_dataloaders",
    "download_and_extract_imdb",
    "evaluate_model",
    "load_dataset",
    "run_eda",
    "split_train_val",
    "train_model",
]
