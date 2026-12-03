"""Batch inference wrapper for SentimentScope."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer

from src.model import DemoGPT


class SentimentPredictor:
    """End-to-end sentiment predictor loading DemoGPT weights and bert-base-uncased tokenizer."""

    def __init__(
        self,
        checkpoint_path: str | Path = "artifacts/sentimentscope_best.pt",
        config: Optional[Dict[str, Any]] = None,
        metrics_path: str | Path = "artifacts/evaluation_metrics.json",
        tokenizer_name: str = "bert-base-uncased",
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if config is None:
            metrics_file = Path(metrics_path)
            if not metrics_file.is_file():
                raise FileNotFoundError(
                    f"Model config not provided and metrics file not found at {metrics_file}."
                )
            with open(metrics_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            config = payload["model_config"]

        self.config = dict(config)
        self.max_length = int(self.config.get("context_size", 256))
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        self.model = DemoGPT(self.config)
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_batch(self, reviews: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment label, text label, and confidence percentage for a list of raw reviews."""
        if not reviews:
            return []

        encodings = self.tokenizer(
            reviews,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = encodings["input_ids"].to(self.device)
        logits = self.model(input_ids)
        probs = torch.softmax(logits, dim=-1)
        pred_labels = torch.argmax(probs, dim=-1)

        results: List[Dict[str, Any]] = []
        for review, prob_row, label_tensor in zip(reviews, probs, pred_labels):
            label = int(label_tensor.item())
            confidence = float(prob_row[label].item() * 100.0)
            results.append(
                {
                    "review": review,
                    "sentiment": "Positive" if label == 1 else "Negative",
                    "label": label,
                    "confidence": round(confidence, 2),
                }
            )
        return results
