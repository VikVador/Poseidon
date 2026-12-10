r"""Learning rate and averages of the weights for long trainings without a fixed end (EDM2)."""

__all__ = [
    "PowerEMA",
    "posthoc_coefficients",
    "std_to_exponent",
    "warmup_inverse_sqrt",
]

import copy
import numpy as np
import torch
import torch.nn as nn

from collections.abc import Sequence


# The learning rate stays constant then decreases as 1/√t, and averages with power-function profiles are saved as
# snapshots, from which an average of any width is rebuilt after the training (Karras et al., 2024, arXiv 2312.02696)
def warmup_inverse_sqrt(
    optimizer: torch.optim.Optimizer,
    lr_start: float,
    lr_peak: float,
    warmup_steps: int,
    reference_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    r"""Build a linear warmup, then a constant learning rate decreasing as 1/√t after reference_steps.

    Arguments:
        optimizer       : Optimizer whose learning rate is scheduled, created with lr = lr_peak.
        lr_start        : Learning rate at step 0.
        lr_peak         : Learning rate at the end of the warmup.
        warmup_steps    : Number of steps of the linear warmup.
        reference_steps : Step after which the learning rate decreases as lr_peak √(reference_steps / t).

    Returns:
        scheduler : Learning rate scheduler.
    """

    # Security
    assert lr_peak > 0, f"ERROR - lr_peak must be positive, got {lr_peak}."
    assert 0 <= warmup_steps <= reference_steps, (
        f"ERROR - 0 <= warmup_steps <= reference_steps, got {warmup_steps}, {reference_steps}."
    )

    def factor(step: int) -> float:
        r"""Compute the learning rate divided by lr_peak.

        Arguments:
            step : Optimizer step.

        Returns:
            factor : Learning rate divided by lr_peak.
        """

        if step < warmup_steps:
            return (lr_start + (lr_peak - lr_start) * step / warmup_steps) / lr_peak

        return 1 / np.sqrt(max(step / reference_steps, 1.0))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def std_to_exponent(std: float | np.ndarray) -> np.ndarray:
    r"""Find the exponent γ of the power-function profile t^γ whose relative width is std.

    Arguments:
        std : Relative standard deviation σ_rel of the averaging profile, e.g. 0.05 or 0.10.

    Returns:
        gamma : Exponent of the profile, with the shape of std.
    """

    # σ_rel⁻² = (γ + 2)² (γ + 3) / (γ + 1), a cubic in γ whose largest real root is the exponent
    std = np.asarray(std, dtype=np.float64)
    gamma = [np.roots([1, 7, 16 - s, 12 - s]).real.max() for s in std.flatten() ** -2]

    return np.asarray(gamma, dtype=np.float64).reshape(std.shape)


def profile_overlap(
    t_a: np.ndarray, std_a: np.ndarray, t_b: np.ndarray, std_b: np.ndarray
) -> np.ndarray:
    r"""Compute the inner product of two power-function averaging profiles ending at t_a and t_b.

    Arguments:
        t_a   : Ends of the first profiles, broadcastable with the others.
        std_a : Relative widths of the first profiles.
        t_b   : Ends of the second profiles.
        std_b : Relative widths of the second profiles.

    Returns:
        overlap : Integral of the product of the two profile densities.
    """

    gamma_a, gamma_b = std_to_exponent(std_a), std_to_exponent(std_b)
    ratio = t_a / t_b
    exponent = np.where(t_a < t_b, gamma_b, -gamma_a)

    return (
        (gamma_a + 1)
        * (gamma_b + 1)
        * ratio**exponent
        / ((gamma_a + gamma_b + 1) * np.maximum(t_a, t_b))
    )


def posthoc_coefficients(
    t_snapshots: Sequence[float],
    std_snapshots: Sequence[float],
    t_target: float,
    std_target: float,
) -> np.ndarray:
    r"""Find the combination of saved averages closest to the average of a new width, by least squares.

    Arguments:
        t_snapshots   : Step at which each snapshot was saved (N,).
        std_snapshots : Relative width of the average of each snapshot (N,).
        t_target      : Step at which the new average ends, usually the last one.
        std_target    : Relative width of the new average.

    Returns:
        coefficients : Weights of the snapshots, summing to 1 (N,).
    """

    t_in = np.asarray(t_snapshots, dtype=np.float64)
    std_in = np.asarray(std_snapshots, dtype=np.float64)

    # Security
    assert t_in.shape == std_in.shape, (
        f"ERROR - one width per snapshot, got {t_in.shape} and {std_in.shape}."
    )
    assert np.all(t_in > 0) and t_target > 0, (
        "ERROR - The steps of the snapshots must be positive."
    )

    gram = profile_overlap(t_in[:, None], std_in[:, None], t_in[None, :], std_in[None, :])
    target = profile_overlap(t_in, std_in, np.float64(t_target), np.float64(std_target))
    coefficients = np.linalg.solve(gram, target)

    return coefficients / coefficients.sum()


class PowerEMA(nn.Module):
    r"""Creates averages of the weights of a model with power-function profiles, one per relative width.

    Arguments:
        model : Model whose weights are averaged.
        stds  : Relative width σ_rel of each average, the last one being used for the validation.
    """

    def __init__(self, model: nn.Module, stds: Sequence[float] = (0.05, 0.10)) -> None:
        super().__init__()

        # Security
        assert len(stds) > 0 and all(0 < s < 0.28 for s in stds), (
            f"ERROR - Each width must be in (0, 0.28), got {stds}."
        )

        self.stds = list(stds)
        self.averages = nn.ModuleList([copy.deepcopy(model).requires_grad_(False) for _ in stds])
        self.register_buffer("step", torch.zeros((), dtype=torch.int64))

    @property
    def module(self) -> nn.Module:
        r"""The average used for the validation, the widest."""

        return self.averages[-1]

    @torch.no_grad()
    def update_parameters(self, model: nn.Module) -> None:
        r"""Update the averages with the current weights, after one optimizer step.

        Arguments:
            model : Model whose weights are averaged.
        """

        self.step += 1
        t = self.step.item()

        # The first step copies the weights, since (1 - 1/t) is 0
        for std, average in zip(self.stds, self.averages, strict=True):
            beta = (1 - 1 / t) ** (std_to_exponent(std) + 1)
            for p_average, p_model in zip(average.parameters(), model.parameters(), strict=True):
                p_average.lerp_(p_model.detach(), float(1 - beta))
            for b_average, b_model in zip(average.buffers(), model.buffers(), strict=True):
                b_average.copy_(b_model)
