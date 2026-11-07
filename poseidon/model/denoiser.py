r"""Denoiser of the states, an azula ViT with EDM preconditioning."""

__all__ = [
    "LogitSchedule",
    "Backbone",
    "create_denoiser",
    "loss_denoiser",
    "noise_time",
]

import math
import torch
import torch.nn as nn

from azula.denoise import KarrasDenoiser
from azula.nn.layers import SineEncoding
from azula.nn.unet import UNet
from azula.nn.vit import ViT
from azula.noise import RectifiedSchedule, Schedule, VESchedule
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


class Backbone(nn.Module):
    r"""Creates the network of the denoiser, a ViT modulated by the noise level and the date, given the sin/cos mesh.

    The tokens of the ViT gather patches of more values than their channels, so that they cannot carry the noise of
    each pixel: a convolutional head at full resolution refines the output of the ViT, which removes the small noise.

    Arguments:
        mod_features  : Number of features D of the embeddings of the noise level and of the date.
        head_channels : Number of channels of the convolutional head, without head if 0.
        head_blocks   : Number of residual blocks of the convolutional head.
        config_vit    : Keyword arguments of the azula ViT (hid_channels, hid_blocks, patch_size, ...).
    """

    def __init__(
        self,
        mod_features: int = 256,
        head_channels: int = 0,
        head_blocks: int = 1,
        **config_vit: Any,
    ) -> None:
        super().__init__()

        # The mesh is rebuilt at loading (not saved)
        self.register_buffer("mesh", get_weights_mesh(), persistent=False)

        self.embedding = nn.Sequential(
            SineEncoding(mod_features, omega=1e3),
            nn.Linear(mod_features, mod_features),
            nn.SiLU(),
            nn.Linear(mod_features, mod_features),
        )

        self.embedding_date = nn.Sequential(
            nn.Linear(2, mod_features),
            nn.SiLU(),
            nn.Linear(mod_features, mod_features),
        )

        self.vit = ViT(
            in_channels=C,
            out_channels=C,
            cond_channels=len(self.mesh),
            mod_features=mod_features,
            spatial=2,
            **config_vit,
        )

        # A small noise on states of order 1 is lost in bfloat16, so the states enter the tokens in float32, which
        # then keep a residual stream in float32
        in_proj = self.vit.in_proj
        self.vit.in_proj = Float32Linear(in_proj.in_features, in_proj.out_features)

        # A single level U-Net is a stack of modulated residual convolutions, given the noisy states and the ViT output
        self.head = None
        if head_channels > 0:
            self.head = UNet(
                in_channels=2 * C,
                out_channels=C,
                cond_channels=len(self.mesh),
                mod_features=mod_features,
                hid_channels=[head_channels],
                hid_blocks=[head_blocks],
                spatial=2,
            )

            # The first convolution sees the small noise as differences between neighbouring pixels, in float32
            in_proj = self.head.in_proj
            self.head.in_proj = Float32Conv2d(
                in_proj.in_channels,
                in_proj.out_channels,
                in_proj.kernel_size,
                padding=in_proj.padding,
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

        mesh = self.mesh.expand(len(x_t), *self.mesh.shape).to(x_t)
        mod = self.embedding(c_time) + self.embedding_date(date.to(x_t))
        y = self.vit(x_t, mod, cond=mesh)

        if self.head is None:
            return y

        return y + self.head(torch.cat([x_t, y], dim=1), mod, cond=mesh)


def create_denoiser(
    schedule: str = "logit",
    sigma_min: float = 1e-3,
    sigma_max: float = 1e3,
    rho: float = 2.0,
    standardization: str = "global",
    **config_backbone: Any,
) -> KarrasDenoiser:
    r"""Create the EDM denoiser of the states.

    Arguments:
        schedule        : Noise schedule, 'logit' (the paper), 've' (log-linear) or 'rectified' (both from azula).
        sigma_min       : Smallest noise level σ/α.
        sigma_max       : Largest noise level σ/α.
        rho             : Spread of the log noise levels of the logit schedule.
        standardization : Standardization of the states the denoiser learns, 'global' or 'daily' (see PoseidonDataset).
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

    denoiser = KarrasDenoiser(backbone=Backbone(**config_backbone), schedule=schedules[schedule]())

    # The states generated by the denoiser are brought back to physical units with the same standardization
    denoiser.standardization = standardization

    return denoiser


def load_matching_weights(model: nn.Module, state: dict[str, Tensor]) -> list[str]:
    r"""Load the weights of a state whose shapes match the model, the others keeping their initialization.

    Arguments:
        model : Model to load the weights into.
        state : Saved weights, e.g. of a checkpoint with another patch size.

    Returns:
        skipped : Names of the weights of the model left at their initialization.
    """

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


def loss_denoiser(
    denoiser: KarrasDenoiser,
    x: Tensor,
    weights: Tensor,
    t: Tensor | None = None,
    **kwargs: Any,
) -> Tensor:
    r"""Compute the weighted denoising loss of EDM over the sea pixels.

    Arguments:
        denoiser : Denoiser of the states.
        x        : Clean standardized states (B, C, Y, X), 0 on land.
        weights  : Weights of each pixel (C, Y, X), 0 on land and summing to 1.
        t        : Times (B,), uniform in [0, 1] if None.
        kwargs   : Conditioning of the denoiser, e.g. the date.

    Returns:
        loss : Mean over the batch of the weighted squared errors, in units of the noise-free output.
    """

    if t is None:
        t = torch.rand(len(x), device=x.device)

    alpha_t, sigma_t = denoiser.schedule(t)
    alpha_t, sigma_t = alpha_t[:, None, None, None], sigma_t[:, None, None, None]
    x_t = alpha_t * x + sigma_t * torch.randn_like(x)

    # The weight λ = 1 + (α/σ)² gives each noise level an error of the order of 1
    x_hat = denoiser(x_t, t, **kwargs).mean.float()
    error = (1 + (alpha_t / sigma_t) ** 2) * (x_hat - x) ** 2

    return (weights * error).sum((-3, -2, -1)).mean()
