import torch
import torch.nn as nn
import torch.nn.functional as F
from model.blocks import ConditionMLP,ResidualTransformerBlock,PositionalEncoding

class AttentionPooling(nn.Module):
    """Simple temporal attention pooling.
    Input: [B, T, d_model] -> Output: [B, d_model]
    """
    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Linear(d_model, 1, bias=False)

    def forward(self, h):
        a = self.score(h).squeeze(-1)
        w = torch.softmax(a, dim=1)
        pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        return pooled, w

class Encoder(nn.Module):
    """Transformer encoder replacing the original CNN encoder."""
    def __init__(self, latent_dim=10, label_dim=0, seq_len=250,
                 d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.label_dim = label_dim
        self.seq_len = seq_len
        self.epsilon = 1e-5

        in_channels = 1 + label_dim

        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len)

        self.transformer_blocks = nn.ModuleList([
            ResidualTransformerBlock(d_model, nhead) for _ in range(num_layers)
        ])

        self.attn_pool = AttentionPooling(d_model)

        self.fc = nn.Linear(d_model, 64)
        self.z_mean = nn.Linear(64, latent_dim)
        self.z_log_var = nn.Linear(64, latent_dim)

    def forward(self, x):
        """Forward: expect input shape [B, 1+label_dim, 250]. Returns (z_mean, z_log_var)."""
        x = x.permute(0, 2, 1)
        h = self.input_proj(x)
        h = self.pos_encoding(h)

        for block in self.transformer_blocks:
            h = block(h)

        pooled, attn_w = self.attn_pool(h)
        h = F.leaky_relu(self.fc(pooled))

        z_mean = self.z_mean(h)
        z_log_var = F.softplus(self.z_log_var(h)) + self.epsilon
        return z_mean, z_log_var

class Decoder(nn.Module):
    """Decoder mapping latent vectors to output sequences."""
    def __init__(self,seq_len=250,
                 latent_dim=10, label_dim=0,cond_dim=16,
                 d_model=64, nhead=4,num_layers=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.label_dim = label_dim
        self.seq_len = seq_len
        self.d_model = d_model
        self.fc = nn.Linear(latent_dim, seq_len * d_model)

        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len)
        self.transformer_blocks = nn.ModuleList([
            ResidualTransformerBlock(d_model, nhead)
            for _ in range(num_layers)
        ])

        if label_dim > 0:
            self.cond_mlp = ConditionMLP(label_dim=label_dim, cond_dim=cond_dim)
            self.film_proj = nn.Linear(cond_dim, 2 * d_model)
        else:
            self.cond_mlp = None
            self.film_proj = None

        self.output_proj = nn.Linear(d_model, 1)
        self.post_smooth = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=9,
            padding=4,
            bias=False
        )

    def _compute_film_params(self, y):
        """
        y: [B, label_dim]
        gamma, beta: [B, 1, d_model]
        """
        if self.cond_mlp is None or y is None:
            return None, None
        cond_vec = self.cond_mlp(y)  # [B, cond_dim]
        gamma_beta = self.film_proj(cond_vec)  # [B, 2*d_model]
        gamma, beta = gamma_beta.chunk(2, dim=-1)  #  [B, d_model]
        gamma = gamma.unsqueeze(1)  # [B, 1, D]
        beta = beta.unsqueeze(1)  # [B, 1, D]
        return gamma, beta

    def forward(self, z, y=None):
        """Forward pass: map latent `z` (and optional label `y`) to output sequence."""
        h = self.fc(z)
        h = h.view(z.size(0), self.seq_len, self.d_model)
        h = self.pos_encoding(h)

        gamma, beta = self._compute_film_params(y)

        for block in self.transformer_blocks:
            h = block(h, gamma=gamma, beta=beta)

        x = self.output_proj(h)
        x = x.transpose(1, 2)
        x = self.post_smooth(x)
        x = x.transpose(1, 2)
        x = x.squeeze(-1)
        return x