import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
import math
# -----------------------------
# Base VAE (β-VAE)
# -----------------------------
class BaseVAE(nn.Module):
    def __init__(self, encoder, decoder, mlp,
                 coefficients,loss_mode, dataset_size=1024, dist=Normal):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.mlp = mlp
        self.coefficients = coefficients
        self.loss_mode = loss_mode
        self.dataset_size = dataset_size
        self.dist = dist

        self.loss_tracker = 0.0
        self.recon_tracker = 0.0
        self.kl_tracker = 0.0
        self.mi_tracker = 0.0
        self.tc_tracker = 0.0
        self.dwkl_tracker = 0.0

    @property
    def latent_dim(self):
        return self.encoder.latent_dim

    def reparameterize(self, mean, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std

    def encode(self, x, label=None):
        x = x.permute(0, 2, 1)
        if label is None or torch.all(label == 0):
            x_cond = x
        else:
            label = label.unsqueeze(2).repeat(1, 1, x.size(2))
            x_cond = torch.cat([x, label], dim=1)
        z_mean, z_log_var = self.encoder(x_cond)
        z = self.reparameterize(z_mean, z_log_var)
        return z_mean, z_log_var, z

    def decode(self, z, label=None):
        device = next(self.decoder.parameters()).device
        if isinstance(z, np.ndarray):
            z = torch.from_numpy(z).float()
        z = z.to(device)
        if label is None or torch.all(label == 0):
            return self.decoder(z)
        else:
            label = label.to(device)
            return self.decoder(z,label)

    def forward(self, x, label=None):
        z_mean, z_log_var, z = self.encode(x)
        reconstruction = self.decode(z, label)
        return reconstruction, z_mean, z_log_var, z

    def compute_mi(self, z_mean, z_log_var, z):
        """
        Importance-weighted mutual information estimation for monitoring.
        Does not affect BaseVAE loss.
        """
        batch_size, nz = z_mean.shape
        device = z.device
        std = torch.exp(0.5 * z_log_var)

        log_qz_x = Normal(z_mean, std).log_prob(z).sum(dim=1)

        mu_i = z_mean.unsqueeze(0)
        std_i = std.unsqueeze(0)
        z_j = z.unsqueeze(1)
        log_qz_prob = Normal(mu_i, std_i).log_prob(z_j).sum(dim=2)

        N = float(self.dataset_size)
        W = torch.full((batch_size, batch_size), 1.0 / (N * (batch_size - 1)), device=device)
        W.view(-1)[::batch_size + 1] = 1.0 / N
        logiw = torch.log(W)

        log_qz = torch.logsumexp(logiw + log_qz_prob, dim=0)

        mi = torch.mean(log_qz_x - log_qz)
        return mi

    def compute_loss(self, x, reconstruction, z_mean, z_log_var, z):
        x = x.squeeze(-1)
        batch_size = x.size(0)
        recon_loss = F.mse_loss(reconstruction, x, reduction="sum") / float(batch_size)

        kl_per_sample = 0.5 * torch.sum(torch.exp(z_log_var) + z_mean**2 - 1 - z_log_var, dim=1)
        kl_loss = torch.mean(kl_per_sample)

        beta = self.coefficients.get("beta", 1.0)
        loss = recon_loss + beta * kl_loss

        mi = self.compute_mi(z_mean, z_log_var, z)

        self.loss_tracker = loss.item()
        self.recon_tracker = recon_loss.item()
        self.kl_tracker = kl_loss.item()
        self.mi_tracker = mi.item()
        self.tc_tracker = 0.0
        self.dwkl_tracker = 0.0

        return {"loss": loss,
            "recon": recon_loss,
            "kl": kl_loss,
            "mi": mi}

    def get_metrics(self):
        return {
            "loss": self.loss_tracker,
            "recon": self.recon_tracker,
            "kl": self.kl_tracker,
            "mi": self.mi_tracker,
            "tc": self.tc_tracker,
            "dw_kl": self.dwkl_tracker,
        }

    @torch.no_grad()
    def get_latent(self, x, label=None, device=None):
        """Encode a batch of inputs and return (mu, logvar, z). No gradient computed."""
        if device is None:
            device = next(self.parameters()).device
        if x.device != device:
            x = x.to(device)
        if label is not None and label.device != device:
            label = label.to(device)

        mu, logvar, z = self.encode(x)
        return mu, logvar, z

    @torch.no_grad()
    def sample(self, num_samples=1, label=None):
        z = torch.randn(num_samples, self.latent_dim)
        if next(self.parameters()).is_cuda:
            z = z.cuda()
        return self.decode(z, label)

    def estimate_dataset_mi(self, mi_loader, device, max_samples=2048):
        """Estimate I_q(z, x) over a fixed subset of the dataset for monitoring."""
        self.eval()
        zs, mus, logvars = [], [], []

        with torch.no_grad():
            for batch in mi_loader:
                x = batch[0].to(device)
                label = batch[1].to(device)
                _, mu, logvar, z = self(x, label)
                zs.append(z)
                mus.append(mu)
                logvars.append(logvar)

        Z = torch.cat(zs, dim=0)
        MU = torch.cat(mus, dim=0)
        LOGVAR = torch.cat(logvars, dim=0)

        N = Z.shape[0]
        if N > max_samples:
            idx = torch.randperm(N)[:max_samples]
            Z = Z[idx]
            MU = MU[idx]
            LOGVAR = LOGVAR[idx]
            N = max_samples

        std = torch.exp(0.5 * LOGVAR)

        log_qz_x = Normal(MU, std).log_prob(Z).sum(dim=1)

        z_expand = Z.unsqueeze(1)
        mu_expand = MU.unsqueeze(0)
        std_expand = std.unsqueeze(0)

        log_qz_prob = Normal(mu_expand, std_expand).log_prob(z_expand).sum(dim=2)
        log_qz = torch.logsumexp(log_qz_prob, dim=1) - math.log(N)

        mi = (log_qz_x - log_qz).mean().item()
        return mi