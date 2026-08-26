"""DIP-VAE-I/II with the project's BaseVAE API."""

import torch
import torch.nn.functional as F

from model.bVAE import BaseVAE


def _off_diagonal(matrix):
    n = matrix.size(0)
    return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class DIPVAE(BaseVAE):
    """Penalize aggregated-posterior covariance without changing the backbone."""

    def compute_loss(self, x, reconstruction, z_mean, z_log_var, z):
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

        centered_mu = z_mean - z_mean.mean(dim=0, keepdim=True)
        cov_mu = centered_mu.T @ centered_mu / max(1, batch_size - 1)
        dip_type = str(self.coefficients.get("dip_type", "ii")).lower()
        if dip_type == "i":
            cov = cov_mu
        elif dip_type == "ii":
            cov = cov_mu + torch.diag(torch.exp(z_log_var).mean(dim=0))
        else:
            raise ValueError("dip_type must be 'i' or 'ii'")

        offdiag = _off_diagonal(cov).square().sum()
        diag = (torch.diagonal(cov) - 1.0).square().sum()
        lambda_od = float(self.coefficients.get("lambda_od", 10.0))
        lambda_d = float(self.coefficients.get("lambda_d", 100.0))
        dip_penalty = lambda_od * offdiag + lambda_d * diag
        loss = recon + kl + dip_penalty
        mi = self.compute_mi(z_mean, z_log_var, z)

        self.loss_tracker = loss.item()
        self.recon_tracker = recon.item()
        self.kl_tracker = kl.item()
        self.mi_tracker = mi.item()
        self.tc_tracker = 0.0
        self.dwkl_tracker = 0.0
        return {
            "loss": loss, "recon": recon, "kl": kl, "mi": mi,
            "tc": 0.0, "dw_kl": 0.0, "dip_offdiag": offdiag,
            "dip_diag": diag, "dip_penalty": dip_penalty,
        }
