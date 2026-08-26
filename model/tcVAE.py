import torch
import torch.nn.functional as F
from torch.distributions import Normal
import math
from model.bVAE import BaseVAE


class TCVAE(BaseVAE):

    def compute_loss(self, x, reconstruction, z_mean, z_log_var, z):
        
        device = x.device
        x = x.squeeze(-1)
        batch_size, nz = z_mean.shape
        std = torch.exp(0.5 * z_log_var)

        # ---- 1) log q(z|x)
        log_qz_x = Normal(z_mean, std).log_prob(z).sum(dim=1)

        # ---- 2) log p(z)
        log_pz = Normal(torch.zeros_like(z), torch.ones_like(z)).log_prob(z).sum(dim=1)

        # ---- 3) pairwise log q(z_j | x_i)
        mu_i = z_mean.unsqueeze(0)  # [1,B,D]
        std_i = std.unsqueeze(0)
        z_j = z.unsqueeze(1)  # [B,1,D]
        log_qz_prob_dim = Normal(mu_i, std_i).log_prob(z_j)  # [B,B,D]


        logiw = -math.log(batch_size)

        log_qz = torch.logsumexp(logiw + log_qz_prob_dim.sum(dim=2), dim=1)

        log_qz_product = torch.sum(
            torch.logsumexp(logiw + log_qz_prob_dim, dim=1), dim=1)

        mi = (log_qz_x - log_qz).sum()
        tc = (log_qz - log_qz_product).sum()
        dw_kl = (log_qz_product - log_pz).sum()

        # coefficients
        alpha = self.coefficients.get("mi", 1.0)
        beta = self.coefficients.get("tc", 1.0)
        gamma = self.coefficients.get("dw_kl", 1.0)
        kl_loss = alpha * mi + beta * tc + gamma * dw_kl

        if self.loss_mode == 'MSE':
            recon_loss = F.mse_loss(reconstruction, x, reduction="sum")
        else:
            recon_loss = F.l1_loss(reconstruction, x, reduction="sum")

        loss = (recon_loss + kl_loss) / batch_size

        self.loss_tracker = loss.item()
        self.recon_tracker = recon_loss.item() / batch_size
        self.kl_tracker = kl_loss.item() / batch_size
        self.mi_tracker = mi.item() / batch_size
        self.tc_tracker = tc.item() / batch_size
        self.dwkl_tracker = dw_kl.item() / batch_size

        return {"loss": loss, "recon": recon_loss / batch_size, "kl": self.kl_tracker,
                "mi": self.mi_tracker, "tc": self.tc_tracker, "dw_kl": self.dwkl_tracker}

