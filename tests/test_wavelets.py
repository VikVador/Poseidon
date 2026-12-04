r"""Tests for poseidon.wavelets."""

import pytest
import torch

from poseidon.wavelets import WAVELET_FILTERS
from poseidon.wavelets.data import PairSampler, consecutive_pairs
from poseidon.wavelets.flow import WaveletFlow
from poseidon.wavelets.network import WaveletUNet
from poseidon.wavelets.transform import WaveletTransform, wavelet_matrix


@pytest.mark.parametrize("wavelet", list(WAVELET_FILTERS))
def test_wavelet_matrix_typical(wavelet: str) -> None:
    r"""Determines if the wavelet matrix of each mother wavelet is orthonormal."""

    matrix = wavelet_matrix(32, wavelet)

    assert torch.allclose(matrix @ matrix.T, torch.eye(32, dtype=matrix.dtype), atol=1e-12)


@pytest.mark.parametrize("wavelet", list(WAVELET_FILTERS))
def test_wavelet_transform_typical(wavelet: str) -> None:
    r"""Determines if the multi-level transform has the expected shapes and reconstructs the fields exactly."""

    transform = WaveletTransform((32, 64), wavelet, scales=3)
    x = torch.randn(2, 3, 32, 64, dtype=torch.float64)
    w = transform(x)

    assert [tuple(c.shape) for c in w] == [(2, 3, 4, 16, 32), (2, 3, 4, 8, 16), (2, 3, 4, 4, 8)]
    assert torch.allclose(transform.inverse(w), x, atol=1e-6)


def test_wavelet_transform_edge() -> None:
    r"""Determines if db2 annihilates a linear ramp (two vanishing moments), away from the periodic boundary."""

    transform = WaveletTransform((32, 64), "db2", scales=1)
    ramp = torch.arange(32.0)[None, None, :, None].expand(1, 1, 32, 64)
    details = transform(ramp)[0][0, 0, 1:]

    assert details[:, :-2].abs().max() < 1e-4


def test_wavelet_flow_typical() -> None:
    r"""Determines if the loss is finite with gradients everywhere, and if sampling returns states of the right shape."""

    transform = WaveletTransform((32, 64), "haar", scales=3)
    network = WaveletUNet(
        8, 3, mod_features=32, hid_channels=(16, 16, 32, 32), hid_blocks=(1, 1, 1, 1)
    )
    flow = WaveletFlow(network, transform)
    x, x_next, date = torch.randn(2, 8, 32, 64), torch.randn(2, 8, 32, 64), torch.randn(2, 2)

    loss = flow.loss(x, x_next, date)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in network.parameters())
    assert flow.sample(x, date, steps=2).shape == x.shape


def test_wavelet_flow_edge() -> None:
    r"""Determines if the network sees every scale: perturbing the coarsest interpolant changes the finest velocity."""

    torch.manual_seed(0)
    transform = WaveletTransform((32, 64), "haar", scales=3)
    network = WaveletUNet(
        8, 3, mod_features=32, hid_channels=(16, 16, 32, 32), hid_blocks=(1, 1, 1, 1)
    )
    for p in network.parameters():
        p.data.add_(0.1 * torch.randn_like(p))
    w = [c.flatten(1, 2) for c in transform(torch.randn(1, 8, 32, 64))]
    tau, date = torch.rand(1), torch.randn(1, 2)
    base = network(w, w, tau, date)
    moved = network(w, w[:-1] + [w[-1] + 1.0], tau, date)

    assert not torch.allclose(base[0], moved[0])


def test_consecutive_pairs_edge() -> None:
    r"""Determines if a missing day breaks the pairs around it."""

    dates = ["2010-07-01", "2010-07-02", "2010-07-04", "2010-07-05"]

    assert consecutive_pairs(dates) == [0, 2]


def test_sequence_typical() -> None:
    r"""Determines if the sequences hold consecutive states with their dates."""

    dates = [f"2010-07-{d:02d}" for d in range(1, 11)]
    states = torch.arange(10.0)[:, None, None, None].expand(10, 2, 3, 4)
    sampler = PairSampler(states, dates)
    x, date = sampler.sequence(5, 3)

    assert x.shape == (5, 4, 2, 3, 4) and date.shape == (5, 4, 2)
    assert (x[:, 1:, 0, 0, 0] - x[:, :-1, 0, 0, 0] == 1).all()
    assert torch.allclose(date, sampler.dates[x[:, :, 0, 0, 0].long()])


def test_sequence_edge() -> None:
    r"""Determines if a missing day is never inside a sequence."""

    dates = ["2010-07-01", "2010-07-02", "2010-07-03", "2010-07-05", "2010-07-06"]
    states = torch.arange(5.0)[:, None, None, None].expand(5, 1, 1, 1)
    x, _ = PairSampler(states, dates).sequence(20, 2)

    assert (x[:, 0, 0, 0, 0] == 0).all()


def test_sample_order_edge() -> None:
    r"""Determines if the third-order Adams-Bashforth solver integrates a curved velocity better than Euler."""

    class Velocity(torch.nn.Module):
        r"""Creates a velocity 3 tau^2, whose integral over the flow time is exactly 1."""

        def forward(
            self, current: list, interpolant: list, tau: torch.Tensor, date: torch.Tensor
        ) -> list:
            return [3 * tau[:, None, None, None] ** 2 * torch.ones_like(w) for w in interpolant]

    flow = WaveletFlow(Velocity(), WaveletTransform((8, 8), "haar", scales=1))
    x, date = torch.zeros(1, 1, 8, 8), torch.zeros(1, 2)
    errors = {}
    for order in (1, 3):
        torch.manual_seed(0)
        noise = flow.states([torch.randn_like(c) for c in flow.coefficients(x)])
        torch.manual_seed(0)
        sample = flow.sample(x, date, steps=10, order=order)
        exact = noise + flow.states([torch.ones_like(c) for c in flow.coefficients(x)])
        errors[order] = (sample - exact).abs().max().item()

    assert errors[3] < errors[1] / 10


def test_increment_typical() -> None:
    r"""Determines if the normalized increment and the next state are inverse of each other."""

    transform = WaveletTransform((32, 64), "haar", scales=3)
    network = WaveletUNet(
        8, 3, mod_features=32, hid_channels=(16, 16, 32, 32), hid_blocks=(1, 1, 1, 1)
    )
    flow = WaveletFlow(network, transform, channels=8)
    flow.scale.copy_(torch.rand(8, 1, 1) + 0.5)
    x, x_next = torch.randn(2, 8, 32, 64), torch.randn(2, 8, 32, 64)

    assert torch.allclose(flow.next_state(x, flow.target(x, x_next)), x_next, atol=1e-6)
