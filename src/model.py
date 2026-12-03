"""Modular Transformer architecture (DemoGPT) for binary sentiment classification."""

from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):
    """Single scaled dot-product causal self-attention head."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        d_embed = config["d_embed"]
        head_size = config["head_size"]
        context_size = config["context_size"]
        dropout_rate = config["dropout_rate"]
        use_bias = config.get("use_bias", False)

        self.head_size = head_size
        self.Q_weights = nn.Linear(d_embed, head_size, bias=use_bias)
        self.K_weights = nn.Linear(d_embed, head_size, bias=use_bias)
        self.V_weights = nn.Linear(d_embed, head_size, bias=use_bias)
        self.register_buffer("tril", torch.tril(torch.ones(context_size, context_size)))
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        q = self.Q_weights(x)
        k = self.K_weights(x)
        v = self.V_weights(x)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return weights @ v


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention with output linear projection."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        heads_num = config["heads_num"]
        head_size = config["head_size"]
        d_embed = config["d_embed"]
        dropout_rate = config["dropout_rate"]
        use_bias = config.get("use_bias", False)

        self.heads = nn.ModuleList([AttentionHead(config) for _ in range(heads_num)])
        self.proj = nn.Linear(heads_num * head_size, d_embed, bias=use_bias)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.proj(concat))


class FeedForward(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        d_embed = config["d_embed"]
        dropout_rate = config["dropout_rate"]
        use_bias = config.get("use_bias", False)

        self.net = nn.Sequential(
            nn.Linear(d_embed, 4 * d_embed, bias=use_bias),
            nn.GELU(),
            nn.Linear(4 * d_embed, d_embed, bias=use_bias),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-LayerNorm Transformer block with residual connections."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        d_embed = config["d_embed"]
        self.layer_norm_1 = nn.LayerNorm(d_embed)
        self.multi_head = MultiHeadAttention(config)
        self.layer_norm_2 = nn.LayerNorm(d_embed)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.multi_head(self.layer_norm_1(x))
        x = x + self.feed_forward(self.layer_norm_2(x))
        return x


class DemoGPT(nn.Module):
    """Custom Transformer encoder/decoder classifier with mean pooling."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        self.config = dict(config)
        vocabulary_size = config["vocabulary_size"]
        context_size = config["context_size"]
        d_embed = config["d_embed"]
        layers_num = config["layers_num"]
        num_classes = config.get("num_classes", 2)

        self.token_embedding_layer = nn.Embedding(vocabulary_size, d_embed)
        self.positional_embedding_layer = nn.Embedding(context_size, d_embed)
        self.layers = nn.Sequential(*[Block(config) for _ in range(layers_num)])
        self.layer_norm = nn.LayerNorm(d_embed)
        self.classifier = nn.Linear(d_embed, num_classes, bias=config.get("use_bias", False))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, T = token_ids.shape
        tok_emb = self.token_embedding_layer(token_ids)
        pos_ids = torch.arange(T, device=token_ids.device)
        pos_emb = self.positional_embedding_layer(pos_ids)

        x = tok_emb + pos_emb
        x = self.layers(x)
        x = self.layer_norm(x)
        pooled = torch.mean(x, dim=1)
        logits = self.classifier(pooled)
        return logits
