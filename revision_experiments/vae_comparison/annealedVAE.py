"""AnnealedVAE (capacity-controlled beta-VAE) with the project's BaseVAE API."""

import torch
import torch.nn.functional as F

from model.bVAE import BaseVAE


class AnnealedVAE(BaseVAE):
    """Burgess et al. capacity annealing while preserving BaseVAE state keys."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_step = 0

    def set_global_step(self, step):
        self.global_step = int(step)

    def current_capacity(self):
        c_max = float(self.coefficients.get("capacity_max", 25.0))
        c_steps = max(1, int(self.coefficients.get("capacity_steps", 100000)))
        return c_max * min(1.0, self.global_step / c_steps)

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
        capacity = kl.new_tensor(self.current_capacity())
        gamma = float(self.coefficients.get("gamma", 100.0))
        loss = recon + gamma * torch.abs(kl - capacity)
        mi = self.compute_mi(z_mean, z_log_var, z)

        self.loss_tracker = loss.item()
        self.recon_tracker = recon.item()
        self.kl_tracker = kl.item()
        self.mi_tracker = mi.item()
        self.tc_tracker = 0.0
        self.dwkl_tracker = 0.0
        return {
            "loss": loss, "recon": recon, "kl": kl, "mi": mi,
            "tc": 0.0, "dw_kl": 0.0, "capacity": capacity,
        }
