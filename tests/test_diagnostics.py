r"""Tests for poseidon.diagnostics."""

from azula.noise import VESchedule

from poseidon.diagnostics.generate import stopping_step


def test_stopping_step_typical() -> None:
    r"""Determines if the sampler of the prior stops at the step where the noise reaches 1e-3."""

    schedule = VESchedule(sigma_min=1e-5, sigma_max=1e3)

    assert stopping_step(schedule, steps=256, sigma_stop=1e-3) == 192


def test_stopping_step_edge() -> None:
    r"""Determines if a stopping level below the smallest noise level runs every step."""

    schedule = VESchedule(sigma_min=1e-5, sigma_max=1e3)

    assert stopping_step(schedule, steps=256, sigma_stop=1e-6) == 256
