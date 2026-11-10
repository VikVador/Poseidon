r"""Tests for poseidon.model."""

import pytest
import torch

from azula.denoise import KarrasDenoiser
from azula.noise import RectifiedSchedule, VESchedule

from poseidon.data import C, X, Y
from poseidon.model import (
    Backbone,
    LogitSchedule,
    load_matching_weights,
    loss_denoiser,
    noise_time,
)


class Identity(torch.nn.Module):
    r"""Creates a backbone whose denoiser returns its noisy input."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x_t: torch.Tensor, c_time: torch.Tensor) -> torch.Tensor:
        r"""Return the scaled noisy input, such that c_skip x_t + c_out x_t / c_in = x_t."""
        sigma = torch.exp(c_time).reshape(-1, 1, 1, 1)
        return x_t * sigma + self.weight


def test_logit_schedule_typical() -> None:
    r"""Determines if the schedule spans exactly [σ_min, σ_max], increases, and is inverted by time."""

    schedule = LogitSchedule(sigma_min=1e-4, sigma_max=1e4, rho=2.0)
    t = torch.linspace(0, 1, 11, dtype=torch.float64)
    alpha, sigma = schedule(t)

    assert torch.allclose(alpha, torch.ones_like(t))
    assert torch.allclose(sigma[[0, -1]], torch.tensor([1e-4, 1e4], dtype=torch.float64))
    assert torch.all(sigma.diff() > 0)
    assert torch.allclose(schedule.time(sigma), t, atol=1e-9)


def test_logit_schedule_edge() -> None:
    r"""Determines if the middle of the schedule is the geometric mean of its bounds, whatever the spread."""

    for rho in (0.5, 1.0, 3.0):
        _, sigma = LogitSchedule(sigma_min=1e-2, sigma_max=1e2, rho=rho)(torch.tensor(0.5))
        assert torch.isclose(sigma, torch.tensor(1.0), atol=1e-6)


def test_loss_denoiser_typical() -> None:
    r"""Determines if a denoiser returning its noisy input has a loss of about 1 + σ² at each noise level."""

    torch.manual_seed(0)
    schedule = LogitSchedule(sigma_min=1e-3, sigma_max=1e3)
    denoiser = KarrasDenoiser(backbone=Identity(), schedule=schedule)
    x = torch.randn(64, 3, 16, 16)
    weights = torch.ones(3, 16, 16) / (3 * 16 * 16)

    for sigma in (1e-3, 1e-1, 1.0):
        t = schedule.time(torch.full((64,), sigma))
        loss = loss_denoiser(denoiser, x, weights, t)
        assert abs(loss.item() - (1 + sigma**2)) < 0.05 * (1 + sigma**2)


def test_loss_denoiser_edge() -> None:
    r"""Determines if pixels of zero weight, such as the land, never count in the loss."""

    schedule = LogitSchedule()
    denoiser = KarrasDenoiser(backbone=Identity(), schedule=schedule)
    weights = torch.zeros(3, 16, 16)

    assert loss_denoiser(denoiser, torch.randn(4, 3, 16, 16), weights).item() == 0.0


def test_noise_time_typical() -> None:
    r"""Determines if the bisection finds the times of noise levels, for the schedules of azula and of the paper."""

    sigma = torch.tensor([1e-4, 1e-2, 1.0, 1e2], dtype=torch.float64)
    schedules = [
        VESchedule(sigma_min=1e-5, sigma_max=1e4),
        RectifiedSchedule(alpha_min=1e-4, sigma_min=1e-5),
        LogitSchedule(1e-4, 1e4),
    ]

    for schedule in schedules:
        alpha, sigma_t = schedule(noise_time(schedule, sigma))
        assert torch.allclose(sigma_t / alpha, sigma, rtol=1e-6)


def test_noise_time_edge() -> None:
    r"""Determines if the variance exploding schedule is log-linear, the middle time giving the geometric mean."""

    schedule = VESchedule(sigma_min=1e-5, sigma_max=1e5)
    t = noise_time(schedule, torch.tensor(1.0, dtype=torch.float64))

    assert torch.isclose(t, torch.tensor(0.5, dtype=torch.float64))


def test_load_matching_weights_typical() -> None:
    r"""Determines if it loads the weights of the same shape and leaves the input projection of another size."""

    source = torch.nn.ModuleDict({
        "in_proj": torch.nn.Linear(8, 4),
        "block": torch.nn.Linear(4, 4),
    })
    target = torch.nn.ModuleDict({
        "in_proj": torch.nn.Linear(2, 4),
        "block": torch.nn.Linear(4, 4),
    })
    in_proj = target["in_proj"].weight.clone()

    skipped = load_matching_weights(target, source.state_dict())

    assert skipped == ["in_proj.weight"]
    assert torch.equal(target["block"].weight, source["block"].weight)
    assert torch.equal(target["in_proj"].bias, source["in_proj"].bias)
    assert torch.equal(target["in_proj"].weight, in_proj)


def test_load_matching_weights_edge() -> None:
    r"""Determines if a state of the same architecture leaves no weight at its initialization."""

    source, target = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    assert load_matching_weights(target, source.state_dict()) == []
    assert torch.equal(target.weight, source.weight)


def test_load_matching_weights_prefixes() -> None:
    r"""Determines if it renames the prefixes of the state, e.g. a ViT moved into the bottleneck of a U-Net."""

    source = torch.nn.ModuleDict({"vit": torch.nn.Linear(4, 4)})
    target = torch.nn.ModuleDict({
        "unet": torch.nn.ModuleDict({"bottleneck": torch.nn.Linear(4, 4)})
    })

    skipped = load_matching_weights(target, source.state_dict(), {"vit.": "unet.bottleneck."})

    assert skipped == []
    assert torch.equal(target["unet"]["bottleneck"].weight, source["vit"].weight)


@pytest.mark.integration
def test_backbone_unet_typical() -> None:
    r"""Determines if the U-ViT keeps the shape of the states and reuses the blocks of a plain ViT."""

    config = {"hid_channels": 64, "hid_blocks": 2, "attention_heads": 4, "patch_size": 2}
    vit = Backbone(mod_features=16, **config)
    uvit = Backbone(mod_features=16, encoder_channels=[16, 32], encoder_blocks=1, **config)

    skipped = load_matching_weights(uvit, vit.state_dict(), {"vit.": "unet.bottleneck."})
    x_t = torch.randn(2, C, Y, X)
    y = uvit(x_t, torch.zeros(2), torch.zeros(2, 2))

    assert y.shape == x_t.shape
    assert not any("bottleneck.blocks." in name for name in skipped)
    assert torch.equal(
        uvit.unet.bottleneck.blocks[0].ffn[0].weight, vit.vit.blocks[0].ffn[0].weight
    )


@pytest.mark.integration
def test_backbone_date_channels_typical() -> None:
    r"""Determines if the date in channels changes the output while the modulation only sees the noise level."""

    config = {"hid_channels": 32, "hid_blocks": 1, "attention_heads": 4, "patch_size": 4}
    backbone = Backbone(mod_features=64, head_channels=8, date_channels=True, **config)
    x_t, c_time = torch.randn(1, C, Y, X), torch.zeros(1)

    # The zero initialization of the gates hides the inputs, which random gates reveal
    for module in backbone.modules():
        if hasattr(module, "ada_zero") and module.ada_zero is not None:
            torch.nn.init.normal_(module.ada_zero[0].bias)

    winter = backbone(x_t, c_time, torch.tensor([[0.0, 1.0]]))
    summer = backbone(x_t, c_time, torch.tensor([[0.0, -1.0]]))

    assert backbone.embedding_date is None
    assert winter.shape == x_t.shape
    assert not torch.allclose(winter, summer)


@pytest.mark.integration
def test_backbone_token_channels_typical() -> None:
    r"""Determines if a projection of the patches narrower than the blocks keeps the shape of the states."""

    config = {"hid_channels": 64, "hid_blocks": 1, "attention_heads": 4, "patch_size": 2}
    backbone = Backbone(
        mod_features=16, encoder_channels=[16, 32], encoder_blocks=1, token_channels=24, **config
    )
    x_t = torch.randn(1, C, Y, X)

    y = backbone(x_t, torch.zeros(1), torch.zeros(1, 2))

    assert y.shape == x_t.shape
    assert backbone.unet.bottleneck.in_proj[0].out_features == 24
