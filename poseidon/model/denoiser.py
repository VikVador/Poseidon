r"""Denoiser of the states, an azula ViT with EDM preconditioning."""

__all__ = [
    "LogitSchedule",
    "Backbone",
    "DayEmbedding",
    "LossWeighting",
    "create_denoiser",
    "errors_denoiser",
    "load_matching_weights",
    "loss_denoiser",
    "noise_time",
    "sample_time",
    "weighted_loss",
]

import math
import torch
import torch.nn as nn

from azula.denoise import Denoiser, KarrasDenoiser, SimpleDenoiser
from azula.nn.layers import SineEncoding
from azula.nn.unet import UNet
from azula.nn.vit import ViT
from azula.noise import RectifiedSchedule, Schedule, VESchedule
from collections.abc import Sequence
from torch import Tensor
from typing import Any

from poseidon.data import C
from poseidon.data.weights import get_weights_mesh


class LogitSchedule(Schedule):
    r"""Creates a variance exploding schedule whose log noise level is the logit of the time.

    The noise levels concentrate around their geometric mean, where denoising is the hardest,
    and the schedule spans exactly [σ_min, σ_max] for t in [0, 1].

    Arguments:
        sigma_min : Noise level at t = 0.
        sigma_max : Noise level at t = 1.
        rho       : Spread of the log noise levels around their geometric mean.
    """

    def __init__(self, sigma_min: float = 1e-3, sigma_max: float = 1e3, rho: float = 2.0) -> None:
        # Security
        assert 0 < sigma_min < sigma_max, (
            f"ERROR - 0 < sigma_min < sigma_max, got {sigma_min}, {sigma_max}."
        )

        self.log_mid = 0.5 * (math.log(sigma_min) + math.log(sigma_max))
        self.rho = rho
        self.eps = 1 / (1 + (sigma_max / sigma_min) ** (1 / (2 * rho)))

    def __call__(self, t: Tensor) -> tuple[Tensor, Tensor]:
        r"""Compute the signal and noise scales.

        Arguments:
            t : Time, with shape (*).

        Returns:
            alpha_t : Signal scale, ones with shape (*).
            sigma_t : Noise scale, with shape (*).
        """

        t = self.eps + (1 - 2 * self.eps) * t

        return torch.ones_like(t), torch.exp(self.log_mid + self.rho * torch.logit(t))

    def time(self, sigma: Tensor) -> Tensor:
        r"""Find the time of a noise level, the inverse of the schedule.

        Arguments:
            sigma : Noise scale, with shape (*).

        Returns:
            t : Time, with shape (*).
        """

        t = torch.sigmoid((torch.log(sigma) - self.log_mid) / self.rho)

        return (t - self.eps) / (1 - 2 * self.eps)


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


class Backbone(nn.Module):
    r"""Creates the network of the denoiser, a ViT modulated by the noise level and the date, given the sin/cos mesh.

    The tokens of the ViT gather patches of more values than their channels, so that they cannot carry the noise of
    each pixel: a convolutional head at full resolution refines the output of the ViT, which removes the small noise.
    With an encoder, the ViT is the bottleneck of a U-Net (a U-ViT), whose skip connections carry the fine details.

    Arguments:
        mod_features     : Number of features D of the embeddings of the noise level and of the date.
        head_channels    : Number of channels of the convolutional head, without head if 0.
        head_blocks      : Number of residual blocks of the convolutional head.
        encoder_channels : Number of channels of each level of the U-Net around the ViT, without U-Net if empty.
        encoder_blocks   : Number of residual blocks of each level of the U-Net.
        date_channels    : Whether the date enters as two constant channels next to the mesh, instead of modulating.
        date_embedding   : Embedding of the date that modulates, 'linear' (of its sin/cos) or 'day' (DayEmbedding).
        token_channels   : Features of the projection of the patches, before a linear layer to the width of the
                           blocks, 0 to project directly onto that width.
        config_vit       : Keyword arguments of the azula ViT (hid_channels, hid_blocks, patch_size, ...).
    """

    def __init__(
        self,
        mod_features: int = 256,
        head_channels: int = 0,
        head_blocks: int = 1,
        encoder_channels: Sequence[int] = (),
        encoder_blocks: int = 2,
        date_channels: bool = False,
        date_embedding: str = "linear",
        token_channels: int = 0,
        **config_vit: Any,
    ) -> None:
        super().__init__()

        # Security
        assert date_embedding in ("linear", "day"), (
            f"ERROR - date_embedding must be 'linear' or 'day', got {date_embedding}."
        )

        # The mesh is rebuilt at loading (not saved)
        self.register_buffer("mesh", get_weights_mesh(), persistent=False)

        self.embedding = nn.Sequential(
            SineEncoding(mod_features, omega=1e3),
            nn.Linear(mod_features, mod_features),
            nn.SiLU(),
            nn.Linear(mod_features, mod_features),
        )

        # The date modulates with the noise level, or enters next to the mesh so that the modulation is the noise alone
        self.date_channels = date_channels
        self.embedding_date = None
        if not date_channels and date_embedding == "day":
            self.embedding_date = DayEmbedding(mod_features)
        elif not date_channels:
            self.embedding_date = nn.Sequential(
                nn.Linear(2, mod_features),
                nn.SiLU(),
                nn.Linear(mod_features, mod_features),
            )
        cond_channels = len(self.mesh) + 2 * date_channels

        # The U-Net gives the mesh to its first convolution, the ViT then only sees its features
        vit = ViT(
            in_channels=encoder_channels[-1] if encoder_channels else C,
            out_channels=encoder_channels[-1] if encoder_channels else C,
            cond_channels=0 if encoder_channels else cond_channels,
            mod_features=mod_features,
            spatial=2,
            **config_vit,
        )

        # A small noise on states of order 1 is lost in bfloat16, so the states enter the tokens in float32, which
        # then keep a residual stream in float32
        vit.in_proj = Float32Linear(vit.in_proj.in_features, vit.in_proj.out_features)

        # The patches can go through a narrower or wider projection than the blocks, to measure the loss of information
        if token_channels > 0:
            vit.in_proj = nn.Sequential(
                Float32Linear(vit.in_proj.in_features, token_channels),
                nn.Linear(token_channels, vit.in_proj.out_features),
            )

        self.vit, self.unet = vit, None
        if encoder_channels:
            self.vit = None
            self.unet = UNet(
                in_channels=C,
                out_channels=C,
                cond_channels=cond_channels,
                mod_features=mod_features,
                hid_channels=list(encoder_channels),
                hid_blocks=[encoder_blocks] * len(encoder_channels),
                spatial=2,
            )

            # The azula U-Net calls its bottleneck between its descent and its ascent
            self.unet.bottleneck = vit
            self.unet.in_proj = float32_conv(self.unet.in_proj)

        # The output leaves the residual stream in float32 too, as a network predicting the clean state must give back
        # differences smaller than the rounding of bfloat16 (0.4 %)
        if self.unet is None:
            vit.out_proj = Float32Linear(vit.out_proj.in_features, vit.out_proj.out_features)
        else:
            self.unet.out_proj = float32_conv(self.unet.out_proj)

        # A single level U-Net is a stack of modulated residual convolutions, given the noisy states and the ViT output
        self.head = None
        if head_channels > 0:
            self.head = UNet(
                in_channels=2 * C,
                out_channels=C,
                cond_channels=cond_channels,
                mod_features=mod_features,
                hid_channels=[head_channels],
                hid_blocks=[head_blocks],
                spatial=2,
            )

            # The first convolution sees the small noise as differences between neighbouring pixels, and the last
            # one gives back the state, both in float32
            self.head.in_proj = float32_conv(self.head.in_proj)
            self.head.out_proj = float32_conv(self.head.out_proj)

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
        mod = self.embedding(c_time)

        if self.date_channels:
            date = date.to(x_t)[:, :, None, None].expand(-1, -1, *x_t.shape[-2:])
            cond = torch.cat([cond, date], dim=1)
        else:
            mod = mod + self.embedding_date(date.to(x_t))

        y = self.vit(x_t, mod, cond=cond) if self.unet is None else self.unet(x_t, mod, cond=cond)

        if self.head is None:
            return y

        return y + self.head(torch.cat([x_t, y], dim=1), mod, cond=cond)


def create_denoiser(
    schedule: str = "logit",
    sigma_min: float = 1e-3,
    sigma_max: float = 1e3,
    rho: float = 2.0,
    standardization: str = "global",
    preconditioning: str = "karras",
    **config_backbone: Any,
) -> Denoiser:
    r"""Create the denoiser of the states.

    Arguments:
        schedule        : Noise schedule, 'logit' (the paper), 've' (log-linear) or 'rectified' (both from azula).
        sigma_min       : Smallest noise level σ/α.
        sigma_max       : Largest noise level σ/α.
        rho             : Spread of the log noise levels of the logit schedule.
        standardization : Standardization of the states the denoiser learns, 'global' or 'daily' (see PoseidonDataset).
        preconditioning : 'karras' (EDM, the network mixes the noise and the state) or 'clean' (the network predicts
                          the clean state at every noise level, Li and He, 2025, arXiv 2511.13720).
        config_backbone : Keyword arguments of the Backbone.

    Returns:
        denoiser : Denoiser D(x_t, t, date) ≈ E[x | x_t, date].
    """

    schedules = {
        "logit": lambda: LogitSchedule(sigma_min=sigma_min, sigma_max=sigma_max, rho=rho),
        "ve": lambda: VESchedule(sigma_min=sigma_min, sigma_max=sigma_max),
        "rectified": lambda: RectifiedSchedule(alpha_min=1 / sigma_max, sigma_min=sigma_min),
    }

    # Security
    assert schedule in schedules, (
        f"ERROR - schedule must be one of {list(schedules)}, got {schedule}."
    )
    assert preconditioning in ("karras", "clean"), (
        f"ERROR - preconditioning must be 'karras' or 'clean', got {preconditioning}."
    )

    denoisers = {"karras": KarrasDenoiser, "clean": SimpleDenoiser}
    denoiser = denoisers[preconditioning](
        backbone=Backbone(**config_backbone), schedule=schedules[schedule]()
    )

    # The states generated by the denoiser are brought back to physical units with the same standardization
    denoiser.standardization = standardization

    return denoiser


def load_matching_weights(
    model: nn.Module,
    state: dict[str, Tensor],
    prefixes: dict[str, str] | None = None,
) -> list[str]:
    r"""Load the weights of a state whose shapes match the model, the others keeping their initialization.

    Arguments:
        model    : Model to load the weights into.
        state    : Saved weights, e.g. of a checkpoint with another patch size.
        prefixes : Prefixes of the names of the state renamed into those of the model, e.g. a ViT moved in a U-Net.

    Returns:
        skipped : Names of the weights of the model left at their initialization.
    """

    for old, new in (prefixes or {}).items():
        state = {
            new + name[len(old) :] if name.startswith(old) else name: w
            for name, w in state.items()
        }

    shapes = {name: weight.shape for name, weight in model.state_dict().items()}
    matching = {name: weight for name, weight in state.items() if shapes.get(name) == weight.shape}
    model.load_state_dict(matching, strict=False)

    return sorted(set(shapes) - set(matching))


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
    distribution: str = "uniform",
    mu: float = 0.0,
    scale: float = 1.0,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Draw the times of the training noise levels.

    Arguments:
        schedule     : Noise schedule.
        size         : Number of times B.
        distribution : 'uniform' in time, or 'laplace' in log signal-to-noise ratio λ = -2 log(σ/α), centred on mu
                       with a scale (Hang et al., 2024, arXiv 2407.03297).
        mu           : Centre of the Laplace distribution of λ (0 is σ = α, where signal and noise balance).
        scale        : Scale of the Laplace distribution of λ.
        device       : Device of the times.

    Returns:
        t : Times in [0, 1] (B,), in float32.
    """

    # Security
    assert distribution in ("uniform", "laplace"), (
        f"ERROR - distribution must be 'uniform' or 'laplace', got {distribution}."
    )
    assert scale > 0, f"ERROR - scale must be positive, got {scale}."

    if distribution == "uniform":
        return torch.rand(size, device=device)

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
        x        : Clean standardized states (B, C, Y, X), 0 on land.
        weights  : Weights of each pixel (C, Y, X), 0 on land and summing to 1.
        t        : Times (B,), uniform in [0, 1] if None.
        kwargs   : Conditioning of the denoiser, e.g. the date.

    Returns:
        error     : Weighted squared error of each state (B,), in units of the noise-free output.
        log_sigma : Log noise level log(σ/α) of each state (B,).
    """

    if t is None:
        t = torch.rand(len(x), device=x.device)

    alpha_t, sigma_t = denoiser.schedule(t)
    alpha_t, sigma_t = alpha_t[:, None, None, None], sigma_t[:, None, None, None]
    x_t = alpha_t * x + sigma_t * torch.randn_like(x)

    # The weight λ = 1 + (α/σ)² gives each noise level an error of the order of 1
    x_hat = denoiser(x_t, t, **kwargs).mean.float()
    lambda_t = 1 + (alpha_t / sigma_t) ** 2

    # A network predicting the clean state cannot copy its input exactly, so its weight is bounded as in azula
    if isinstance(denoiser, SimpleDenoiser):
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
        x         : Clean standardized states (B, C, Y, X), 0 on land.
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
