"""Adjusted module."""

import torch
import torch.nn as nn


class ConditionMLP(torch.nn.Module):
    """Conditional injection layer."""
    def __init__(self, label_dim=6, cond_dim=16):
        super().__init__()
        self.label_dim = label_dim
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(self.label_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, cond_dim),
            torch.nn.ReLU()
        )
        self.cond_dim = cond_dim

    def forward(self, y):
        return self.mlp(y)

class ResidualTransformerBlock(nn.Module):
    """Transformer block with residual connection and LayerNorm."""
    def __init__(self, d_model, nhead, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,                             
            dim_feedforward=dim_feedforward,         
            dropout=dropout,
            batch_first=True  
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, gamma=None, beta=None):
        """Apply transformer layer followed by LayerNorm. Optionally apply FiLM modulation."""
        residual = x
        h = self.transformer_layer(x)
        h = self.norm(residual + h)

        if gamma is not None and beta is not None:
            h = (1 + gamma) * h + beta

        return h

class PositionalEncoding(nn.Module):
    """Learnable positional encoding."""
    def __init__(self, d_model, max_len=500):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.xavier_uniform_(self.pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]