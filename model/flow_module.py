"""Conditional normalizing flow utilities.
Includes dimension-wise affine and affine coupling blocks and loss helpers.
Supports MMD and conditional NLL training."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelMLP(nn.Module):
    def __init__(self, label_dim: int, out_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(label_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)



class DimWiseAffine(nn.Module):
    def __init__(self, latent_dim: int, label_dim: int, hidden: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.mlp = LabelMLP(label_dim, latent_dim * 2, hidden)
        nn.init.zeros_(self.mlp.net[-1].weight)
        nn.init.zeros_(self.mlp.net[-1].bias)

    def _get_params(self, y: torch.Tensor):
        params = self.mlp(y)                        # [B, 2D]
        log_s, m = params.chunk(2, dim=-1)          # [B, D]
        log_s = torch.tanh(log_s) * 3.0             
        return log_s, m

    def forward(self, eps: torch.Tensor, y: torch.Tensor):
        log_s, m = self._get_params(y)
        z = eps * torch.exp(log_s) + m
        return z

    def inverse(self, z: torch.Tensor, y: torch.Tensor):
        log_s, m = self._get_params(y)
        eps = (z - m) * torch.exp(-log_s)
        return eps

    def log_det(self, y: torch.Tensor) -> torch.Tensor:
        """Log-determinant of Jacobian: sum over log scale per sample."""
        log_s, _ = self._get_params(y)
        return log_s.sum(dim=-1)


class AffineCouplingBlock(nn.Module):
    def __init__(self, latent_dim: int, label_dim: int,
                 hidden: int = 128, reverse: bool = False):
        super().__init__()
        self.d1 = latent_dim // 2
        self.d2 = latent_dim - self.d1
        self.reverse = reverse          

        cond_dim = hidden
        self.label_emb = LabelMLP(label_dim, cond_dim, hidden=64)

        in_dim  = (self.d2 if reverse else self.d1) + cond_dim
        out_dim = (self.d1 if reverse else self.d2) * 2   # log_s + t

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _get_params(self, z_cond: torch.Tensor, y: torch.Tensor):
        cond   = self.label_emb(y)
        net_in = torch.cat([z_cond, cond], dim=-1)
        params = self.net(net_in)
        log_s, t = params.chunk(2, dim=-1)
        log_s = torch.tanh(log_s) * 2.0             
        return log_s, t

    def forward(self, z: torch.Tensor, y: torch.Tensor):
        z1, z2 = z[:, :self.d1], z[:, self.d1:]
        if not self.reverse:
            log_s, t = self._get_params(z1, y)
            z2_out = z2 * torch.exp(log_s) + t
            return torch.cat([z1, z2_out], dim=-1)
        else:
            log_s, t = self._get_params(z2, y)
            z1_out = z1 * torch.exp(log_s) + t
            return torch.cat([z1_out, z2], dim=-1)

    def inverse(self, z: torch.Tensor, y: torch.Tensor):
        z1, z2 = z[:, :self.d1], z[:, self.d1:]
        if not self.reverse:
            log_s, t = self._get_params(z1, y)
            z2_inv = (z2 - t) * torch.exp(-log_s)
            return torch.cat([z1, z2_inv], dim=-1)
        else:
            log_s, t = self._get_params(z2, y)
            z1_inv = (z1 - t) * torch.exp(-log_s)
            return torch.cat([z1_inv, z2], dim=-1)

    def log_det(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Log-determinant of Jacobian for coupling block."""
        z1, z2 = z[:, :self.d1], z[:, self.d1:]
        if not self.reverse:
            log_s, _ = self._get_params(z1, y)
        else:
            log_s, _ = self._get_params(z2, y)
        return log_s.sum(dim=-1)
    
    def inverse_and_logdet(self, z, y):
        z1, z2 = z[:, :self.d1], z[:, self.d1:]
        if not self.reverse:
            log_s, t = self._get_params(z1, y)
            z2_inv = (z2 - t) * torch.exp(-log_s)
            return torch.cat([z1, z2_inv], dim=-1), -log_s.sum(-1)
        else:
            log_s, t = self._get_params(z2, y)
            z1_inv = (z1 - t) * torch.exp(-log_s)
            return torch.cat([z1_inv, z2], dim=-1), -log_s.sum(-1)



class ConditionalFlow(nn.Module):
    def __init__(self, latent_dim: int = 8, label_dim: int = 6,
                 n_coupling: int = 3, hidden: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.label_dim  = label_dim

        self.dim_affine = DimWiseAffine(latent_dim, label_dim, hidden=hidden)
        self.couplings  = nn.ModuleList([
            AffineCouplingBlock(latent_dim, label_dim,
                                hidden=hidden, reverse=(i % 2 == 1))
            for i in range(n_coupling)
        ])

    def forward(self, eps: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """ε → z_y  (generation direction)"""
        z = self.dim_affine(eps, y)
        for coupling in self.couplings:
            z = coupling(z, y)
        return z

    def inverse(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """z_real → ε_hat  (NLL training direction)"""
        # reverse order, each layer's analytic inverse
        for coupling in reversed(self.couplings):
            z = coupling.inverse(z, y)
        eps = self.dim_affine.inverse(z, y)
        return eps


    def cond_nll(self, z_real, y):
        log_det_total = torch.zeros(z_real.shape[0], device=z_real.device)
        z = z_real
        for coupling in reversed(self.couplings):
            z, ld = coupling.inverse_and_logdet(z, y)  
            log_det_total = log_det_total + ld


        log_s, m = self.dim_affine._get_params(y)
        z = (z - m) * torch.exp(-log_s)
        log_det_total = log_det_total - log_s.sum(-1)

        log_pz = -0.5 * (z ** 2 + math.log(2 * math.pi)).sum(-1)
        return -(log_pz + log_det_total).mean()

    @torch.no_grad()
    def sample(self, y: torch.Tensor) -> torch.Tensor:
        eps = torch.randn(y.shape[0], self.latent_dim, device=y.device)
        return self.forward(eps, y)


def mmd_loss(x: torch.Tensor, y: torch.Tensor,
             sigmas: tuple = (0.5, 1.0, 2.0, 5.0)) -> torch.Tensor:
    """Multi-scale RBF MMD."""
    def rbf(a, b, s):
        diff = a.unsqueeze(1) - b.unsqueeze(0)
        return torch.exp(-(diff ** 2).sum(-1) / (2 * s ** 2))
    loss = torch.tensor(0.0, device=x.device)
    for s in sigmas:
        loss = loss + rbf(x, x, s).mean() + rbf(y, y, s).mean() - 2 * rbf(x, y, s).mean()
    return loss


def swd_loss(x: torch.Tensor, y: torch.Tensor, n_proj: int = 64) -> torch.Tensor:
    """Sliced Wasserstein Distance."""
    assert x.shape[0] == y.shape[0]
    proj   = F.normalize(torch.randn(n_proj, x.shape[1], device=x.device), dim=1)
    x_proj = (x @ proj.T).sort(dim=0).values
    y_proj = (y @ proj.T).sort(dim=0).values
    return ((x_proj - y_proj) ** 2).mean()


def moment_match_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-dimension mean + variance matching."""
    mean_loss = (x.mean(0) - y.mean(0)).pow(2).mean()
    var_loss  = (x.var(0)  - y.var(0) ).pow(2).mean()
    return mean_loss + var_loss