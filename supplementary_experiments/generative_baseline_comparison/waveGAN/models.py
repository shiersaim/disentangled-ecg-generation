"""Five-class adaptation of the SSSD-ECG conditional WaveGAN* baseline."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConditionalBatchNorm1d(nn.Module):
    def __init__(self, num_features: int, condition_dim: int) -> None:
        super().__init__()
        self.num_features = num_features
        self.condition_dim = condition_dim
        self.bn = nn.BatchNorm1d(num_features, affine=False)
        self.affine = nn.Linear(condition_dim, num_features * 2, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.affine.weight[:self.num_features].normal_(1.0, 0.02)
            self.affine.weight[self.num_features:].zero_()

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x [B,C,L], got {tuple(x.shape)}")
        if condition.shape != (x.shape[0], self.condition_dim):
            raise ValueError(
                f"Expected condition [{x.shape[0]},{self.condition_dim}], "
                f"got {tuple(condition.shape)}"
            )
        gamma, beta = self.affine(condition.float()).chunk(2, dim=1)
        return gamma.unsqueeze(-1) * self.bn(x) + beta.unsqueeze(-1)


class Transpose1dLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int = 11,
        upsample: int | None = None,
        output_padding: int = 1,
    ) -> None:
        super().__init__()
        self.upsample = upsample
        if upsample:
            self.layer = nn.Sequential(
                nn.Upsample(scale_factor=upsample, mode="nearest"),
                nn.ConstantPad1d(kernel_size // 2, value=0),
                nn.Conv1d(in_channels, out_channels, kernel_size, stride),
            )
        else:
            self.layer = nn.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                output_padding,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class CondWaveGANGenerator(nn.Module):
    """Official WaveGAN* topology with configurable five-dimensional condition."""

    def __init__(
        self,
        model_size: int = 50,
        num_channels: int = 8,
        latent_dim: int = 1000,
        condition_dim: int = 5,
        upsample: bool = True,
    ) -> None:
        super().__init__()
        if model_size % 10:
            raise ValueError("model_size must be divisible by 10")
        self.model_size = model_size
        self.num_channels = num_channels
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.noise_channels = num_channels

        self.fc1 = nn.Linear(latent_dim, 5 * model_size)
        stride = 1 if upsample else 4
        scale = 5 if upsample else None
        self.deconv_2 = Transpose1dLayer(
            5 * model_size, 3 * model_size, 25, stride, upsample=scale
        )
        self.deconv_3 = Transpose1dLayer(
            3 * model_size, model_size, 25, stride, upsample=1 if upsample else None
        )
        self.deconv_5 = Transpose1dLayer(
            model_size, model_size // 2, 25, stride, upsample=scale
        )
        self.deconv_6 = Transpose1dLayer(
            model_size // 2, model_size // 5, 25, stride,
            upsample=1 if upsample else None,
        )
        self.deconv_7 = Transpose1dLayer(
            model_size // 5, num_channels, 25, stride, upsample=scale
        )
        self.bn2 = ConditionalBatchNorm1d(3 * model_size, condition_dim)
        self.bn3 = ConditionalBatchNorm1d(model_size, condition_dim)
        self.bn5 = ConditionalBatchNorm1d(model_size // 2, condition_dim)
        self.bn6 = ConditionalBatchNorm1d(model_size // 5, condition_dim)
        self.bn7 = ConditionalBatchNorm1d(num_channels, condition_dim)
        self.apply(self._init_weights)
        for module in self.modules():
            if isinstance(module, ConditionalBatchNorm1d):
                module.reset_parameters()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.LazyLinear):
            return
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, noise: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        expected = (noise.shape[0], self.noise_channels, self.latent_dim)
        if tuple(noise.shape) != expected:
            raise ValueError(f"Expected noise {expected}, got {tuple(noise.shape)}")
        x = F.relu(self.fc1(noise))
        x = x.reshape(noise.shape[0], 5 * self.model_size, -1)
        x = F.relu(self.bn2(self.deconv_2(x), condition))
        x = F.relu(self.bn3(self.deconv_3(x), condition))
        x = F.relu(self.bn5(self.deconv_5(x), condition))
        x = F.relu(self.bn6(self.deconv_6(x), condition))
        return torch.tanh(self.bn7(self.deconv_7(x), condition))

    def sample_noise(
        self, batch_size: int, device: torch.device | str
    ) -> torch.Tensor:
        return torch.empty(
            batch_size, self.noise_channels, self.latent_dim, device=device
        ).uniform_(-1.0, 1.0)


class PhaseShuffle(nn.Module):
    def __init__(self, shift_factor: int) -> None:
        super().__init__()
        self.shift_factor = shift_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shift_factor == 0 or not self.training:
            return x
        shifts = torch.randint(
            -self.shift_factor,
            self.shift_factor + 1,
            (x.shape[0],),
            device=x.device,
        )
        output = x.clone()
        for shift in shifts.unique().tolist():
            indices = torch.nonzero(shifts == shift, as_tuple=False).flatten()
            if shift > 0:
                output[indices] = F.pad(
                    x[indices, ..., :-shift], (shift, 0), mode="reflect"
                )
            elif shift < 0:
                output[indices] = F.pad(
                    x[indices, ..., -shift:], (0, -shift), mode="reflect"
                )
        return output


class CondWaveGANDiscriminator(nn.Module):
    """Unconditional WaveGAN* critic, matching the released baseline."""

    def __init__(
        self,
        model_size: int = 50,
        num_channels: int = 8,
        shift_factor: int = 2,
        alpha: float = 0.2,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        sizes = (
            (num_channels, model_size, 2),
            (model_size, 2 * model_size, 2),
            (2 * model_size, 5 * model_size, 2),
            (5 * model_size, 10 * model_size, 2),
            (10 * model_size, 20 * model_size, 4),
            (20 * model_size, 25 * model_size, 4),
        )
        self.convs = nn.ModuleList(
            nn.Conv1d(cin, cout, 25, stride=stride, padding=11)
            for cin, cout, stride in sizes
        )
        self.shuffles = nn.ModuleList(
            PhaseShuffle(shift_factor) for _ in range(len(self.convs) - 1)
        )
        self.fc = nn.LazyLinear(1)
        self.apply(CondWaveGANGenerator._init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, conv in enumerate(self.convs):
            x = F.leaky_relu(conv(x), negative_slope=self.alpha)
            if index < len(self.shuffles):
                x = self.shuffles[index](x)
        return self.fc(x.flatten(1))
