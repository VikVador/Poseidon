r"""Tests for poseidon.model."""

import math
import pytest
import torch

from azula.denoise import SimpleDenoiser
from azula.noise import RectifiedSchedule, VESchedule

from poseidon.data import C, X, Y
from poseidon.model import (
    Backbone,
    DayEmbedding,
    Head,
    LossWeighting,
    create_denoiser,
    loss_denoiser,
    noise_time,
    sample_time,
    upgrade_checkpoint,
    warm_start,
)


class Identity(torch.nn.Module):
    r"""Creates a backbone whose denoiser returns its noisy input."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x_t: torch.Tensor, c_time: torch.Tensor) -> torch.Tensor:
        r"""Return the noisy input, undoing its scaling c_in = 1 / sqrt(1 + σ²)."""
        scale = torch.sqrt(1 + torch.exp(2 * c_time)).reshape(-1, 1, 1, 1)
        return x_t * scale + self.weight


class Zero(torch.nn.Module):
    r"""Creates a backbone whose output is always zero."""

    def forward(self, x_t: torch.Tensor, c_time: torch.Tensor) -> torch.Tensor:
        r"""Return zeros with the shape of the noisy input."""
        return torch.zeros_like(x_t)


def test_loss_denoiser_typical() -> None:
    r"""Determines if a denoiser returning its noisy input has a loss of about 1 + σ² at each noise level."""

    torch.manual_seed(0)
    schedule = VESchedule(sigma_min=1e-3, sigma_max=1e3)
    denoiser = SimpleDenoiser(backbone=Identity(), schedule=schedule)
    x = torch.randn(64, 3, 16, 16)
    weights = torch.ones(3, 16, 16) / (3 * 16 * 16)

    # Above σ = 0.01, the weight 1 + 1/σ² is not bounded
    for sigma in (1e-1, 1.0, 1e1):
        t = noise_time(schedule, torch.full((64,), sigma))
        loss = loss_denoiser(denoiser, x, weights, t)
        assert abs(loss.item() - (1 + sigma**2)) < 0.05 * (1 + sigma**2)


def test_loss_denoiser_edge() -> None:
    r"""Determines if pixels of zero weight, such as the land, never count in the loss."""

    schedule = VESchedule()
    denoiser = SimpleDenoiser(backbone=Identity(), schedule=schedule)
    weights = torch.zeros(3, 16, 16)

    assert loss_denoiser(denoiser, torch.randn(4, 3, 16, 16), weights).item() == 0.0


def test_loss_denoiser_nan() -> None:
    r"""Determines if a value missing in one state leaves the loss finite and ignored in this state alone."""

    schedule = VESchedule(sigma_min=1e-3, sigma_max=1e3)
    denoiser = SimpleDenoiser(backbone=Zero(), schedule=schedule)
    weights = torch.ones(1, 1, 4) / 4
    x = torch.tensor([[[[1.0, 1.0, 1.0, 5.0]]], [[[1.0, 1.0, 1.0, 5.0]]]])
    x[0, 0, 0, 3] = float("nan")

    # At σ = 1 the weight is 2 and a prediction of zero gives 2 x² / 4 per pixel: 3 pixels of 1, then one of 5 as well
    t = noise_time(schedule, torch.ones(2))
    error = [loss_denoiser(denoiser, x[i : i + 1], weights, t[i : i + 1]).item() for i in (0, 1)]

    assert error == pytest.approx([1.5, 14.0], rel=1e-3)


def test_loss_denoiser_clean_edge() -> None:
    r"""Determines if the weight of a denoiser predicting the clean state is bounded at the smallest noise levels."""

    torch.manual_seed(0)
    schedule = VESchedule(sigma_min=1e-5, sigma_max=1e3)
    denoiser = SimpleDenoiser(backbone=Zero(), schedule=schedule)
    x = torch.randn(64, 3, 16, 16)
    weights = torch.ones(3, 16, 16) / (3 * 16 * 16)

    # A prediction of zero has an error of 1 per pixel, its weight 1 + 1/σ² being bounded at 1e4
    loss = loss_denoiser(denoiser, x, weights, torch.zeros(64))

    assert abs(loss.item() - 1e4) < 0.05 * 1e4


def test_loss_weighting_typical() -> None:
    r"""Determines if the learned weighting starts as the plain loss, then learns the log of the error."""

    torch.manual_seed(0)
    schedule = VESchedule(sigma_min=1e-3, sigma_max=1e3)
    denoiser = SimpleDenoiser(backbone=Identity(), schedule=schedule)
    weighting = LossWeighting()
    x = torch.randn(64, 3, 16, 16)
    weights = torch.ones(3, 16, 16) / (3 * 16 * 16)
    t = torch.full((64,), 0.5)

    # The noise is drawn inside the loss, so both losses start from the same seed
    torch.manual_seed(1)
    loss_plain = loss_denoiser(denoiser, x, weights, t)
    torch.manual_seed(1)
    assert torch.isclose(loss_denoiser(denoiser, x, weights, t, weighting=weighting), loss_plain)

    # The minimum of error / exp(u) + u is at u = log(error), here log(1 + σ²) = log 2
    optimizer = torch.optim.Adam(weighting.parameters(), lr=1e-2)
    for _ in range(500):
        optimizer.zero_grad()
        loss_denoiser(denoiser, x, weights, t, weighting=weighting).backward()
        optimizer.step()

    u = weighting(torch.zeros(1))
    assert abs(u.item() - loss_plain.log().item()) < 0.05


def test_loss_weighting_edge() -> None:
    r"""Determines if the weighting stays in float32 under autocast in bfloat16."""

    weighting = LossWeighting()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        u = weighting(torch.linspace(-10, 10, 8))

    assert u.dtype == torch.float32 and u.shape == (8,)


def test_sample_time_typical() -> None:
    r"""Determines if the Laplace times have a log signal-to-noise ratio of median mu and the expected spread."""

    torch.manual_seed(0)
    schedule = VESchedule(sigma_min=1e-5, sigma_max=1e5)
    t = sample_time(schedule, 100_000, mu=1.0, scale=2.0)
    alpha, sigma = schedule(t.double())
    lambda_snr = -2 * torch.log(sigma / alpha)

    # Half of a Laplace distribution lies within scale log(2) of its centre
    assert t.dtype == torch.float32
    assert abs(lambda_snr.median().item() - 1.0) < 0.05
    assert abs(((lambda_snr - 1.0).abs() < 2.0 * math.log(2)).float().mean().item() - 0.5) < 0.01


def test_sample_time_edge() -> None:
    r"""Determines if the noise levels beyond the schedule fall on its bounds."""

    torch.manual_seed(0)
    schedule = VESchedule(sigma_min=1e-2, sigma_max=1e2)
    t = sample_time(schedule, 10_000, scale=20.0)

    assert t.min() >= 0 and t.max() <= 1
    assert (t < 1e-3).any() and (t > 1 - 1e-3).any()


def test_day_embedding_typical() -> None:
    r"""Determines if two neighbouring days get different embeddings of the expected shape."""

    torch.manual_seed(0)
    embedding = DayEmbedding(features=32)
    days = torch.tensor([100.0, 101.0]) * 2 * math.pi / 366
    date = torch.stack([torch.sin(days), torch.cos(days)], dim=-1)

    y = embedding(date)

    assert y.shape == (2, 32)
    assert not torch.allclose(y[0], y[1])


def test_day_embedding_edge() -> None:
    r"""Determines if the embedding is periodic, the end of a year meeting the start of the next one."""

    torch.manual_seed(0)
    embedding = DayEmbedding(features=64)
    days = torch.tensor([365.999, 0.0]) * 2 * math.pi / 366
    y = embedding(torch.stack([torch.sin(days), torch.cos(days)], dim=-1))

    assert torch.allclose(y[0], y[1], atol=1e-2)


@pytest.mark.integration
def test_backbone_output_float32() -> None:
    r"""Determines if the output of the backbone is in float32 under autocast in bfloat16."""

    config = {"hid_channels": 32, "hid_blocks": 1, "attention_heads": 4, "patch_size": 4}
    backbone = Backbone(
        mod_features=16, encoder_channels=[16], encoder_blocks=[1], head_channels=8, **config
    )

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = backbone(torch.randn(1, C, Y, X), torch.zeros(1), torch.zeros(1, 2))

    assert y.dtype == torch.float32


def test_noise_time_typical() -> None:
    r"""Determines if the bisection finds the times of noise levels, for two schedules of azula."""

    sigma = torch.tensor([1e-4, 1e-2, 1.0, 1e2], dtype=torch.float64)
    schedules = [
        VESchedule(sigma_min=1e-5, sigma_max=1e4),
        RectifiedSchedule(alpha_min=1e-4, sigma_min=1e-5),
    ]

    for schedule in schedules:
        alpha, sigma_t = schedule(noise_time(schedule, sigma))
        assert torch.allclose(sigma_t / alpha, sigma, rtol=1e-6)


def test_noise_time_edge() -> None:
    r"""Determines if the variance exploding schedule is log-linear, the middle time giving the geometric mean."""

    schedule = VESchedule(sigma_min=1e-5, sigma_max=1e5)
    t = noise_time(schedule, torch.tensor(1.0, dtype=torch.float64))

    assert torch.isclose(t, torch.tensor(0.5, dtype=torch.float64))


@pytest.mark.integration
def test_backbone_typical() -> None:
    r"""Determines if the U-ViT keeps the shape of the states and depends on the day of the year."""

    torch.manual_seed(0)
    config = {"hid_channels": 32, "hid_blocks": 1, "attention_heads": 4, "patch_size": 4}
    backbone = Backbone(
        mod_features=16, encoder_channels=[16], encoder_blocks=[1], head_channels=8, **config
    )
    x_t, c_time = torch.randn(1, C, Y, X), torch.zeros(1)

    # The zero initialization of the gates hides the inputs, which random gates reveal
    for module in backbone.modules():
        if hasattr(module, "ada_zero") and module.ada_zero is not None:
            torch.nn.init.normal_(module.ada_zero[0].bias)

    winter = backbone(x_t, c_time, torch.tensor([[0.0, 1.0]]))
    summer = backbone(x_t, c_time, torch.tensor([[0.0, -1.0]]))

    assert winter.shape == x_t.shape
    assert not torch.allclose(winter, summer)


@pytest.mark.integration
def test_create_denoiser_edge() -> None:
    r"""Determines if the configuration of an older checkpoint is read, and a removed option is refused."""

    config = {
        "mod_features": 16,
        "encoder_channels": [16],
        "encoder_blocks": [1],
        "head_channels": 8,
    }
    config |= {"hid_channels": 32, "hid_blocks": 1, "attention_heads": 4, "patch_size": 4}

    denoiser = create_denoiser(
        schedule="ve", preconditioning="clean", date_embedding="day", **config
    )

    assert isinstance(denoiser, SimpleDenoiser)
    with pytest.raises(AssertionError):
        create_denoiser(preconditioning="karras", **config)


# fmt: off
#
# Widths of a small denoiser and of a larger one of the same family
COMMON = {"mod_features": 16, "hid_channels": 32, "attention_heads": 4, "patch_size": 4, "rope": True, "head_channels": 8}
SMALL  = COMMON | {"hid_blocks": 1, "head_blocks": 4, "head_kernel_size": 3, "encoder_channels": [16, 8],  "encoder_blocks": [1, 1]}
LARGE  = COMMON | {"hid_blocks": 3, "head_blocks": 2, "head_kernel_size": 7, "encoder_channels": [16, 32], "encoder_blocks": [2, 1]}
# fmt: on


def create_trained(monkeypatch: pytest.MonkeyPatch, config: dict) -> SimpleDenoiser:
    r"""Create a small denoiser whose weights are all random, as after a training, without the mesh on disk."""

    monkeypatch.setattr("poseidon.model.denoiser.get_weights_mesh", lambda: torch.rand(4, 32, 64))
    denoiser = create_denoiser(**config)
    with torch.no_grad():
        for p in denoiser.parameters():
            p.add_(0.1 * torch.randn_like(p))

    return denoiser


def test_head_edge() -> None:
    r"""Determines if a head of 2 blocks of 7×7 kernels sees 29 pixels, its blocks starting as the identity."""

    torch.manual_seed(0)
    head = Head(2, 1, mod_features=4, channels=4, blocks=2, kernel_size=7)
    for block in head.blocks:
        torch.nn.init.ones_(block.ada_zero[0].bias)

    x = torch.zeros(1, 2, 41, 41, requires_grad=True)
    head.out_norm = torch.nn.Identity()
    for block in head.blocks:
        block.norm = torch.nn.Identity()
    head(x, torch.randn(1, 4))[0, 0, 20, 20].backward()
    rows = torch.nonzero(x.grad.abs().sum((0, 1, 3))).flatten()

    assert rows.min() == 20 - 14 and rows.max() == 20 + 14


def test_upgrade_checkpoint_typical(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the weights of the first checkpoints, with a U-Net as head, load under their current names."""

    denoiser = create_trained(monkeypatch, SMALL)
    side = {"0": "descent.0.0", "1": "descent.0.1", "2": "ascent.0.0", "3": "ascent.0.1"}
    state = {}
    for name, value in denoiser.state_dict().items():
        parts = name.split(".")
        if parts[1:3] == ["head", "blocks"]:
            name = ".".join(["backbone", "head", side[parts[3]], *parts[4:]])
        state[name] = value
    config = {k: v for k, v in SMALL.items() if k != "head_kernel_size"}

    new_config, new_state = upgrade_checkpoint(
        config | {"head_blocks": 2, "encoder_blocks": 1}, state
    )

    assert new_config == SMALL
    assert all(torch.equal(v, new_state[k]) for k, v in denoiser.state_dict().items())


def test_warm_start_typical(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the U-ViT of the larger denoiser gives the output of the smaller one."""

    torch.manual_seed(0)
    small = create_trained(monkeypatch, SMALL)
    large = create_denoiser(**LARGE)
    large.backbone.mesh.copy_(small.backbone.mesh)
    copied = warm_start(large, small.state_dict())
    x, mod = torch.randn(2, C, 32, 64), torch.randn(2, 16)
    cond = small.backbone.mesh.expand(2, -1, -1, -1)
    a, b = (d.backbone.unet(x, mod, cond=cond) for d in (small, large))

    assert 0 < copied < sum(p.numel() for p in small.parameters())
    assert torch.allclose(a, b, atol=1e-3 * a.abs().max().item())


def test_warm_start_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if every weight of the larger denoiser learns after a few updates, none staying stuck at 0."""

    torch.manual_seed(0)
    small = create_trained(monkeypatch, SMALL)
    large = create_denoiser(**LARGE)
    warm_start(large, small.state_dict())
    start = {name: p.detach().clone() for name, p in large.named_parameters()}

    optimizer = torch.optim.Adam(large.parameters(), lr=1e-3)
    x, weights = torch.randn(2, C, 32, 64), torch.ones(C, 32, 64) / (C * 32 * 64)
    for _ in range(5):
        optimizer.zero_grad()
        loss_denoiser(
            large, x, weights, torch.full((2,), 0.6), date=torch.tensor([[0.0, 1.0]] * 2)
        ).backward()
        optimizer.step()

    for name, p in large.named_parameters():
        moved = (p.detach() != start[name]).flatten(1) if p.ndim > 1 else p != start[name]
        assert moved.any(-1).all(), f"{name} has outputs that never learn"
