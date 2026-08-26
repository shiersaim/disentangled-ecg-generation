"""FactorVAE backbone and latent discriminator."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.bVAE import BaseVAE


class FactorDiscriminator(nn.Module):
    def __init__(self, latent_dim, hidden_dim=1000, hidden_layers=5):
        super().__init__()
        layers = []
        in_dim = latent_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.LeakyReLU(0.2, inplace=True)])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, z):
        return self.network(z)


def permute_dims(z):
    """Independently permute each latent dimension across the batch."""
    if z.ndim != 2:
        raise ValueError("z must have shape [batch, latent_dim]")
    columns = [z[torch.randperm(z.size(0), device=z.device), j] for j in range(z.size(1))]
    return torch.stack(columns, dim=1)


class FactorVAE(BaseVAE):
    """The discriminator is deliberately external, keeping model_best.pt compatible."""

    def compute_loss(self, x, reconstruction, z_mean, z_log_var, z, tc_logits=None):
        x = x.squeeze(-1)
        batch_size = x.size(0)
        if self.loss_mode == "MSE":
            recon = F.mse_loss(reconstruction, x, reduction="sum") / batch_size
        else:
            recon = F.l1_loss(reconstruction, x, reduction="sum") / batch_size

        kl_per_sample = 0.5 * torch.sum(
            torch.exp(z_log_var) + z_mean.square() - 1.0 - z_log_var, dim=1
        )
        kl = kl_per_sample.mean()
        if tc_logits is None:
            tc = z.new_zeros(())
        else:
            tc = (tc_logits[:, 0] - tc_logits[:, 1]).mean()
        gamma = float(self.coefficients.get("gamma", 10.0))
        loss = recon + kl + gamma * tc
        mi = self.compute_mi(z_mean, z_log_var, z)

        self.loss_tracker = loss.item()
        self.recon_tracker = recon.item()
        self.kl_tracker = kl.item()
        self.mi_tracker = mi.item()
        self.tc_tracker = tc.item()
        self.dwkl_tracker = 0.0
        return {
            "loss": loss, "recon": recon, "kl": kl, "mi": mi,
            "tc": tc, "dw_kl": 0.0,
        }

    @staticmethod
    def discriminator_loss(real_logits, permuted_logits):
        real_targets = torch.zeros(real_logits.size(0), dtype=torch.long, device=real_logits.device)
        perm_targets = torch.ones(
            permuted_logits.size(0), dtype=torch.long, device=permuted_logits.device
        )
        return 0.5 * (
            F.cross_entropy(real_logits, real_targets)
            + F.cross_entropy(permuted_logits, perm_targets)
        )
