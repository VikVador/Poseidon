r"""Consecutive daily states of the shelf for the emulator, the ocean variables only, held in memory."""

import numpy as np
import torch

from torch import Tensor

from poseidon.data import DATASET_VARIABLES_OCEAN, Z
from poseidon.data.dataset import PoseidonDataset
from poseidon.data.weights import get_weights_date, get_weights_mask

# The ocean variables come first in a state, the sea surface height (the last channel) is left out
CHANNELS = len(DATASET_VARIABLES_OCEAN) * Z


def load_period(
    date_start: str,
    date_end: str,
    device: torch.device | str = "cpu",
    standardization: str = "global",
) -> tuple[Tensor, list[str]]:
    r"""Load the standardized states of a period, the land set to zero.

    Arguments:
        date_start      : First date (format: 'YYYY-MM-DD').
        date_end        : Last date (format: 'YYYY-MM-DD').
        device          : Device of the states.
        standardization : 'global' (statistics of each channel) or 'daily' (anomalies to the day of the year).

    Returns:
        states : States (T, C, Y, X), C = 4 variables x 32 levels.
        dates  : Date strings of the states, the excluded days of NEMO missing.
    """

    dataset = PoseidonDataset("training", date_start, date_end, standardization=standardization)
    states, dates = zip(*(dataset[i] for i in range(len(dataset))), strict=True)

    return torch.stack([x[:CHANNELS] for x in states]).to(device), list(dates)


def consecutive_pairs(dates: list[str]) -> list[int]:
    r"""Indices of the days whose next day is also in the period.

    Arguments:
        dates : Sorted date strings.

    Returns:
        indices : Indices i such that dates[i + 1] is the day after dates[i].
    """

    days = np.array(dates, dtype="datetime64[D]")

    return [i for i in range(len(days) - 1) if days[i + 1] - days[i] == np.timedelta64(1, "D")]


class PairSampler:
    r"""Creates random batches of (state, next state, date) from the states of a period held in memory.

    Arguments:
        states : States of the period (T, C, Y, X), on the GPU, or on the CPU for long periods.
        dates  : Date strings of the states.
        device : Device of the batches, that of the states by default.
    """

    def __init__(
        self, states: Tensor, dates: list[str], device: torch.device | str | None = None
    ) -> None:
        self.states = states
        self.device = states.device if device is None else torch.device(device)
        self.days = dates
        self.pairs = torch.tensor(consecutive_pairs(dates), device=states.device)
        self.dates = get_weights_date(dates, device=states.device)

        # Security
        assert len(self.pairs) > 0, "ERROR - No pair of consecutive days in the period."

    def __len__(self) -> int:
        r"""Return the number of pairs."""
        return len(self.pairs)

    def batch(
        self, size: int, generator: torch.Generator | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Draw a batch of pairs.

        Arguments:
            size      : Batch size.
            generator : Random generator, fixed to get the same batches at every validation.

        Returns:
            x      : Current states (B, C, Y, X).
            x_next : Next states (B, C, Y, X).
            date   : Sin/cos of the progress of the year of the current states (B, 2).
        """

        i = self.pairs[
            torch.randint(len(self.pairs), (size,), generator=generator, device="cpu").to(
                self.pairs.device
            )
        ]

        return (
            self.states[i].to(self.device),
            self.states[i + 1].to(self.device),
            self.dates[i].to(self.device),
        )

    def sequence(self, size: int, days: int) -> tuple[Tensor, Tensor]:
        r"""Draw sequences of consecutive days.

        Arguments:
            size : Number of sequences.
            days : Number of days after the first one.

        Returns:
            states : States of the sequences (B, days + 1, C, Y, X).
            dates  : Sin/cos of the progress of the year of each state (B, days + 1, 2).
        """

        # A first day is kept if each of the following days is the next one of a pair
        pairs = set(self.pairs.tolist())
        starts = [i for i in pairs if all(i + k in pairs for k in range(days))]

        # Security
        assert len(starts) > 0, (
            f"ERROR - No sequence of {days + 1} consecutive days in the period."
        )

        i = torch.tensor(starts)[torch.randint(len(starts), (size,))]
        i = (i[:, None] + torch.arange(days + 1)).to(self.states.device)

        return self.states[i].to(self.device), self.dates[i].to(self.device)


def fixed_pairs(sampler: PairSampler, count: int) -> tuple[Tensor, Tensor, Tensor]:
    r"""Pairs spread evenly over a period, always the same, to follow the losses on the same days.

    Arguments:
        sampler : Pairs of the period.
        count   : Number of pairs.

    Returns:
        x      : Current states (count, C, Y, X).
        x_next : Next states (count, C, Y, X).
        date   : Sin/cos of the progress of the year of the current states (count, 2).
    """

    i = sampler.pairs[torch.linspace(0, len(sampler) - 1, count).round().long()]

    return (
        sampler.states[i].to(sampler.device),
        sampler.states[i + 1].to(sampler.device),
        sampler.dates[i].to(sampler.device),
    )


def fixed_days(sampler: PairSampler, count: int) -> list[str]:
    r"""Dates of the current states of the pairs of fixed_pairs.

    Arguments:
        sampler : Pairs of the period.
        count   : Number of pairs.

    Returns:
        dates : Date strings.
    """

    i = sampler.pairs[torch.linspace(0, len(sampler) - 1, count).round().long()]

    return [sampler.days[k] for k in i.tolist()]


def increment_scale(sampler: PairSampler) -> Tensor:
    r"""Standard deviation of the daily increment of each channel over the sea, on the pairs of a period.

    Arguments:
        sampler : Pairs of the period.

    Returns:
        scale : Standard deviation (C, 1, 1), at least 1e-3 to keep the normalized increments finite.
    """

    sea = sea_mask(sampler.states.device) > 0
    states, pairs = sampler.states, sampler.pairs

    # One channel at a time, the increments of a long period being too large to hold at once
    scale = torch.stack([
        (states[pairs + 1, c] - states[pairs, c])[:, sea[c]].std().to(sampler.device)
        for c in range(CHANNELS)
    ])

    return scale.clamp(min=1e-3)[:, None, None]


def sea_mask(device: torch.device | str = "cpu") -> Tensor:
    r"""Sea mask of the ocean channels (C, Y, X)."""

    return get_weights_mask(device=device)[:CHANNELS]
