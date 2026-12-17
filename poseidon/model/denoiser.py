r"""Denoiser of the states, an azula U-ViT predicting the clean state."""

__all__ = [
    "Backbone",
    "Head",
    "DayEmbedding",
    "LossWeighting",
    "create_denoiser",
    "errors_denoiser",
    "loss_denoiser",
    "noise_time",
    "sample_time",
    "weighted_loss",
]

import torch
import torch.nn as nn

from azula.denoise import Denoiser, SimpleDenoiser
from azula.nn.layers import RMSNorm, SineEncoding
from azula.nn.unet import UNet, UNetBlock
from azula.nn.vit import ViT
from azula.noise import Schedule, VESchedule
from collections.abc import Sequence
from torch import Tensor
from typing import Any

from poseidon.data import C
from poseidon.data.weights import get_weights_mesh


class Float32Linear(nn.Linear):
    r"""Creates a linear layer computed in float32, even under autocast."""

    def forward(self, x: Tensor) -> Tensor:
        r"""Apply the layer in float32.

        Arguments:
            x : Inputs (*, C_i).

        Returns:
            y : Outputs (*, C_o), in float32.
        """

        with torch.autocast(device_type=x.device.type, enabled=False):
            return super().forward(x.float())


class Float32Conv2d(nn.Conv2d):
    r"""Creates a convolution computed in float32, even under autocast."""

    def forward(self, x: Tensor) -> Tensor:
        r"""Apply the convolution in float32.

        Arguments:
            x : Inputs (B, C_i, Y, X).

        Returns:
            y : Outputs (B, C_o, Y, X), in float32.
        """

        with torch.autocast(device_type=x.device.type, enabled=False):
            return super().forward(x.float())


def float32_conv(conv: nn.Conv2d) -> Float32Conv2d:
    r"""Create a float32 convolution of the same shape, freshly initialized, to replace a convolution.

    Arguments:
        conv : Convolution to replace.

    Returns:
        conv : Convolution computed in float32.
    """

    return Float32Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size, padding=conv.padding
    )


class DayEmbedding(nn.Module):
    r"""Creates an embedding of the day of the year, with harmonics of the year down to a period of a few days.

    Arguments:
        features : Number of features D of the embedding.
    """

    def __init__(self, features: int = 256) -> None:
        super().__init__()

        # Integer harmonics keep the embedding periodic, the 31st of December being next to the 1st of January
        self.register_buffer(
            "harmonics", torch.arange(1, features // 2 + 1).float(), persistent=False
        )
        self.mlp = nn.Sequential(
            nn.Linear(features, features),
            nn.SiLU(),
            nn.Linear(features, features),
        )

    def forward(self, date: Tensor) -> Tensor:
        r"""Embed the date.

        Arguments:
            date : Sin/cos of the progress of the year (*, 2).

        Returns:
            embedding : Embedding of the day of the year (*, D).
        """

        # Two neighbouring days differ by only 0.017 in the sin/cos of the year, but by up to 2 radians in its harmonics
        angle = torch.atan2(date[..., 0], date[..., 1]).float()[..., None] * self.harmonics
        encoding = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)

        return self.mlp(encoding.to(date))


class LossWeighting(nn.Module):
    r"""Creates the learned log-variance u(σ) of the denoising error at each noise level (EDM2).

    Arguments:
        features : Number of features of the encoding of the noise level.
    """

    def __init__(self, features: int = 128) -> None:
        super().__init__()

        # Dividing the error by exp(u) balances the noise levels in the gradient (Karras et al., 2024, arXiv 2312.02696)
        self.encoding = SineEncoding(features, omega=1e3)
        self.linear = nn.Linear(features, 1)

        # Zero at the start, so that the loss begins as the usual EDM loss
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, log_sigma: Tensor) -> Tensor:
        r"""Compute the log-variance of the error.

        Arguments:
            log_sigma : Log noise levels log(σ/α), with shape (B,).

        Returns:
            u : Log-variance of the error at each noise level (B,), in float32.
        """

        with torch.autocast(device_type=log_sigma.device.type, enabled=False):
            return self.linear(self.encoding(log_sigma.float())).squeeze(-1)


class Head(nn.Module):
    r"""Creates a stack of modulated residual convolutions at full resolution, with the layers of the azula U-Net.

    Arguments:
        in_channels  : Number of input channels C_i.
        out_channels : Number of output channels C_o.
        mod_features : Number of modulating features D.
        channels     : Number of channels of the blocks.
        blocks       : Number of residual blocks, of two convolutions each.
        kernel_size  : Kernel size of the convolutions of the blocks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mod_features: int,
        channels: int,
        blocks: int,
        kernel_size: int,
    ) -> None:
        super().__init__()

        # The first convolution sees the small noise as differences between neighbouring pixels, and the last
        # one gives back the state, both in float32
        self.in_proj = Float32Conv2d(in_channels, channels, 3, padding=1)
        self.blocks = nn.ModuleList([
            UNetBlock(channels, mod_features, kernel_size=kernel_size, padding=kernel_size // 2)
            for _ in range(blocks)
        ])
        self.out_norm = RMSNorm(dim=-3)
        self.out_ada_zero = nn.Sequential(nn.Linear(mod_features, 2 * channels))
        self.out_ada_zero[0].weight.data.mul_(1e-2)
        self.out_ada_zero[0].bias.data.zero_()
        self.out_proj = Float32Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, x: Tensor, mod: Tensor) -> Tensor:
        r"""Apply the convolutions.

        Arguments:
            x   : Inputs (B, C_i, Y, X).
            mod : Modulation (B, D).

        Returns:
            y : Outputs (B, C_o, Y, X).
        """

        x = self.in_proj(x)
        for block in self.blocks:
            x = block(x, mod)
        scale, shift = self.out_ada_zero(mod)[..., None, None].chunk(2, dim=-3)

        return self.out_proj((scale + 1) * self.out_norm(x) + shift)


class Backbone(nn.Module):
    r"""Creates the network of the denoiser, a U-ViT modulated by the noise level and the day, given the sin/cos mesh.

    The ViT is the bottleneck of a U-Net (a U-ViT), whose skip connections carry the fine details. Its tokens gather
    patches of more values than their channels, so that they cannot carry the noise of each pixel: a convolutional
    head at full resolution refines the output of the U-ViT, which removes the small noise.

    Arguments:
        mod_features     : Number of features D of the embeddings of the noise level and of the day.
        head_channels    : Number of channels of the convolutional head.
        head_blocks      : Number of residual blocks of the convolutional head.
        head_kernel_size : Kernel size of the residual blocks of the convolutional head.
        encoder_channels : Number of channels of each level of the U-Net around the ViT.
        encoder_blocks   : Number of residual blocks of each level of the U-Net.
        config_vit       : Keyword arguments of the azula ViT (hid_channels, hid_blocks, patch_size, ...).
    """

    def __init__(
        self,
        mod_features: int = 256,
        head_channels: int = 256,
        head_blocks: int = 2,
        head_kernel_size: int = 7,
        encoder_channels: Sequence[int] = (256, 256),
        encoder_blocks: Sequence[int] = (5, 3),
        **config_vit: Any,
    ) -> None:
        super().__init__()

        # Security
        assert head_channels > 0, f"ERROR - head_channels must be positive, got {head_channels}."
        assert len(encoder_channels) == len(encoder_blocks) > 0, (
            f"ERROR - One number of blocks per level, got {encoder_channels} and {encoder_blocks}."
        )

        # The mesh is rebuilt at loading (not saved)
        self.register_buffer("mesh", get_weights_mesh(), persistent=False)

        self.embedding = nn.Sequential(
            SineEncoding(mod_features, omega=1e3),
            nn.Linear(mod_features, mod_features),
            nn.SiLU(),
            nn.Linear(mod_features, mod_features),
        )

        self.embedding_date = DayEmbedding(mod_features)

        # The U-Net gives the mesh to its first convolution, the ViT then only sees its features
        self.unet = UNet(
            in_channels=C,
            out_channels=C,
            cond_channels=len(self.mesh),
            mod_features=mod_features,
            hid_channels=list(encoder_channels),
            hid_blocks=list(encoder_blocks),
            spatial=2,
        )

        # The azula U-Net calls its bottleneck between its descent and its ascent
        self.unet.bottleneck = ViT(
            in_channels=encoder_channels[-1],
            out_channels=encoder_channels[-1],
            cond_channels=0,
            mod_features=mod_features,
            spatial=2,
            **config_vit,
        )

        # A small noise on states of order 1 is lost in bfloat16, so the states and the tokens enter in float32, and
        # the output leaves in float32 too, as a network predicting the clean state must give back differences smaller
        # than the rounding of bfloat16 (0.4 %)
        vit = self.unet.bottleneck
        vit.in_proj = Float32Linear(vit.in_proj.in_features, vit.in_proj.out_features)
        self.unet.in_proj = float32_conv(self.unet.in_proj)
        self.unet.out_proj = float32_conv(self.unet.out_proj)

        # The head is given the noisy states, the output of the U-ViT and the mesh
        self.head = Head(
            in_channels=2 * C + len(self.mesh),
            out_channels=C,
            mod_features=mod_features,
            channels=head_channels,
            blocks=head_blocks,
            kernel_size=head_kernel_size,
        )

    def forward(self, x_t: Tensor, c_time: Tensor, date: Tensor) -> Tensor:
        r"""Predict the preconditioned output of the denoiser.

        Arguments:
            x_t    : Scaled noisy states (B, C, Y, X).
            c_time : Log noise levels log(σ/α), with shape () or (B,).
            date   : Sin/cos of the progress of the year of the states (B, 2).

        Returns:
            y : Output (B, C, Y, X).
        """

        cond = self.mesh.expand(len(x_t), *self.mesh.shape).to(x_t)
        mod = self.embedding(c_time) + self.embedding_date(date.to(x_t))
        y = self.unet(x_t, mod, cond=cond)

        return y + self.head(torch.cat([x_t, y, cond], dim=1), mod)


def create_denoiser(
    sigma_min: float = 1e-5,
    sigma_max: float = 1e3,
    standardization: str = "daily",
    **config_backbone: Any,
) -> Denoiser:
    r"""Create the denoiser of the states, whose network predicts the clean state at every noise level.

    Arguments:
        sigma_min       : Smallest noise level σ of the variance exploding schedule.
        sigma_max       : Largest noise level σ of the variance exploding schedule.
        standardization : Standardization of the states the denoiser learns, 'global' or 'daily' (see PoseidonDataset).
        config_backbone : Keyword arguments of the Backbone.

    Returns:
        denoiser : Denoiser D(x_t, t, date) ≈ E[x | x_t, date].
    """

    # The configurations of the first checkpoints of this model still name the options of the experiments
    assert config_backbone.pop("schedule", "ve") == "ve", (
        "ERROR - Only the 've' schedule is supported."
    )
    assert config_backbone.pop("preconditioning", "clean") == "clean", (
        "ERROR - Only the 'clean' preconditioning is supported."
    )
    assert config_backbone.pop("date_embedding", "day") == "day", (
        "ERROR - Only the 'day' date embedding is supported."
    )

    # Clean-state prediction (Li and He, 2025, arXiv 2511.13720)
    denoiser = SimpleDenoiser(
        backbone=Backbone(**config_backbone),
        schedule=VESchedule(sigma_min=sigma_min, sigma_max=sigma_max),
    )

    # The states generated by the denoiser are brought back to physical units with the same standardization
    denoiser.standardization = standardization

    return denoiser


def noise_time(schedule: Schedule, sigma: Tensor, iterations: int = 64) -> Tensor:
    r"""Find the times of noise levels σ/α, by bisection since the noise level increases with time.

    Arguments:
        schedule   : Noise schedule.
        sigma      : Noise levels σ/α, with shape (*).
        iterations : Number of bisection steps.

    Returns:
        t : Times, with shape (*).
    """

    low, high = (
        torch.zeros_like(sigma, dtype=torch.float64),
        torch.ones_like(sigma, dtype=torch.float64),
    )
    for _ in range(iterations):
        middle = (low + high) / 2
        alpha_t, sigma_t = schedule(middle)
        below = sigma_t / alpha_t < sigma
        low, high = torch.where(below, middle, low), torch.where(below, high, middle)

    return ((low + high) / 2).to(sigma)


def sample_time(
    schedule: Schedule,
    size: int,
    mu: float = 0.0,
    scale: float = 2.0,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Draw the times of the training noise levels, Laplace in log signal-to-noise ratio λ = -2 log(σ/α).

    Arguments:
        schedule : Noise schedule.
        size     : Number of times B.
        mu       : Centre of the Laplace distribution of λ (0 is σ = α, where signal and noise balance).
        scale    : Scale of the Laplace distribution of λ (Hang et al., 2024, arXiv 2407.03297).
        device   : Device of the times.

    Returns:
        t : Times in [0, 1] (B,), in float32.
    """

    # Security
    assert scale > 0, f"ERROR - scale must be positive, got {scale}."

    # Inverse of the cumulative distribution of Laplace, the levels beyond the schedule falling on its bounds
    u = torch.rand(size, device=device, dtype=torch.float64) - 0.5
    lambda_snr = mu - scale * torch.sign(u) * torch.log1p(-2 * u.abs())

    return noise_time(schedule, torch.exp(-lambda_snr / 2)).float()


def errors_denoiser(
    denoiser: Denoiser,
    x: Tensor,
    weights: Tensor,
    t: Tensor | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor]:
    r"""Compute the weighted denoising error of EDM over the sea pixels, for each state of a batch.

    Arguments:
        denoiser : Denoiser of the states.
        x        : Clean standardized states (B, C, Y, X), NaN on land and outside the physical bounds.
        weights  : Weights of each pixel (C, Y, X), 0 on land and summing to 1.
        t        : Times (B,), uniform in [0, 1] if None.
        kwargs   : Conditioning of the denoiser, e.g. the date.

    Returns:
        error     : Weighted squared error of each state (B,), in units of the noise-free output.
        log_sigma : Log noise level log(σ/α) of each state (B,).
    """

    if t is None:
        t = torch.rand(len(x), device=x.device)

    # A value outside the physical bounds that day is treated as the land, 0 in the state and ignored by the loss
    weights = weights * ~torch.isnan(x)
    x = x.nan_to_num(0.0)

    alpha_t, sigma_t = denoiser.schedule(t)
    alpha_t, sigma_t = alpha_t[:, None, None, None], sigma_t[:, None, None, None]
    x_t = alpha_t * x + sigma_t * torch.randn_like(x)

    # The weight λ = 1 + (α/σ)² gives each noise level an error of the order of 1
    x_hat = denoiser(x_t, t, **kwargs).mean.float()
    lambda_t = 1 + (alpha_t / sigma_t) ** 2

    # A network predicting the clean state cannot copy its input exactly, so its weight is bounded as in azula
    lambda_t = lambda_t.clip(max=1e4)

    error = (weights * lambda_t * (x_hat - x) ** 2).sum((-3, -2, -1))

    return error, torch.log(sigma_t / alpha_t).flatten()


def loss_denoiser(
    denoiser: Denoiser,
    x: Tensor,
    weights: Tensor,
    t: Tensor | None = None,
    weighting: LossWeighting | None = None,
    **kwargs: Any,
) -> Tensor:
    r"""Compute the weighted denoising loss of EDM over the sea pixels.

    Arguments:
        denoiser  : Denoiser of the states.
        x         : Clean standardized states (B, C, Y, X), NaN on land and outside the physical bounds.
        weights   : Weights of each pixel (C, Y, X), 0 on land and summing to 1.
        t         : Times (B,), uniform in [0, 1] if None.
        weighting : Learned log-variance u(σ) of the error, which divides it (EDM2), None for the plain EDM loss.
        kwargs    : Conditioning of the denoiser, e.g. the date.

    Returns:
        loss : Mean over the batch of the weighted squared errors, in units of the noise-free output.
    """

    error, log_sigma = errors_denoiser(denoiser, x, weights, t, **kwargs)

    return weighted_loss(error, log_sigma, weighting)


def weighted_loss(
    error: Tensor, log_sigma: Tensor, weighting: LossWeighting | None = None
) -> Tensor:
    r"""Average the denoising errors of a batch, divided by their learned variance if a weighting is given.

    Arguments:
        error     : Weighted squared error of each state (B,).
        log_sigma : Log noise level log(σ/α) of each state (B,).
        weighting : Learned log-variance u(σ) of the error (EDM2), None for the plain mean.

    Returns:
        loss : Mean over the batch.
    """

    if weighting is None:
        return error.mean()

    u = weighting(log_sigma)

    return (error / torch.exp(u) + u).mean()
