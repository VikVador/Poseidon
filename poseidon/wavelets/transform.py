r"""Orthonormal 2D discrete wavelet transform on the GPU, written as products with wavelet matrices."""

import torch
import torch.nn as nn

from torch import Tensor

from poseidon.wavelets import WAVELET_FILTERS


def wavelet_matrix(size: int, wavelet: str) -> Tensor:
    r"""Build the matrix of one level of the 1D orthonormal wavelet transform, with periodic boundaries.

    Arguments:
        size    : Length of the signal, even.
        wavelet : Name of the mother wavelet, a key of WAVELET_FILTERS.

    Returns:
        matrix : Orthonormal matrix (size, size), the low-pass coefficients in its first half of rows.
    """

    # Security
    assert size % 2 == 0, f"ERROR - size must be even, got {size}."
    assert wavelet in WAVELET_FILTERS, (
        f"ERROR - wavelet must be one of {list(WAVELET_FILTERS)}, got {wavelet}."
    )

    low = torch.tensor(WAVELET_FILTERS[wavelet], dtype=torch.float64)
    # The high-pass filter is the quadrature mirror of the low-pass one
    high = low.flip(0) * (-1.0) ** torch.arange(len(low))

    matrix = torch.zeros(size, size, dtype=torch.float64)
    for n in range(size // 2):
        for k in range(len(low)):
            matrix[n, (2 * n + k) % size] += low[k]
            matrix[size // 2 + n, (2 * n + k) % size] += high[k]

    return matrix


class WaveletTransform(nn.Module):
    r"""Creates a multi-level orthonormal 2D wavelet transform, from fine (scale 0) to coarse (scale J - 1).

    Each scale j holds the four sub-bands (LL, LH, HL, HH) of the j-th level, on a grid of (Y / 2^(j+1), X / 2^(j+1)).
    As in the paper, the LL sub-band of every level but the coarsest is kept, though only the coarsest one is used
    by the inverse transform: the others are the input of the next level.

    Arguments:
        size    : Spatial size (Y, X) of the fields, divisible by 2^scales.
        wavelet : Name of the mother wavelet, a key of WAVELET_FILTERS.
        scales  : Number of levels J.
    """

    def __init__(self, size: tuple[int, int], wavelet: str = "haar", scales: int = 3) -> None:
        super().__init__()

        # Security
        Y, X = size
        assert scales >= 1, f"ERROR - scales must be >= 1, got {scales}."
        assert Y % 2**scales == 0 and X % 2**scales == 0, (
            f"ERROR - {size} must be divisible by 2^{scales}."
        )

        self.scales = scales
        for j in range(scales):
            self.register_buffer(
                f"wy{j}", wavelet_matrix(Y // 2**j, wavelet).float(), persistent=False
            )
            self.register_buffer(
                f"wx{j}", wavelet_matrix(X // 2**j, wavelet).float(), persistent=False
            )

    def level(self, x: Tensor, j: int) -> Tensor:
        r"""Apply the level j of the transform.

        Arguments:
            x : Fields (B, C, Y_j, X_j).
            j : Index of the level.

        Returns:
            w : Sub-bands (B, C, 4, Y_j / 2, X_j / 2), in the order LL, LH, HL, HH.
        """

        wy, wx = getattr(self, f"wy{j}"), getattr(self, f"wx{j}")
        y = wy.to(x) @ x @ wx.to(x).T
        h, w = y.shape[-2] // 2, y.shape[-1] // 2

        return torch.stack([y[..., :h, :w], y[..., h:, :w], y[..., :h, w:], y[..., h:, w:]], dim=2)

    def inverse_level(self, w: Tensor, j: int) -> Tensor:
        r"""Invert the level j of the transform.

        Arguments:
            w : Sub-bands (B, C, 4, Y_j / 2, X_j / 2).
            j : Index of the level.

        Returns:
            x : Fields (B, C, Y_j, X_j).
        """

        wy, wx = getattr(self, f"wy{j}"), getattr(self, f"wx{j}")
        top = torch.cat([w[:, :, 0], w[:, :, 2]], dim=-1)
        bottom = torch.cat([w[:, :, 1], w[:, :, 3]], dim=-1)

        # The matrices are orthonormal, their inverse is their transpose
        return wy.to(w).T @ torch.cat([top, bottom], dim=-2) @ wx.to(w)

    def forward(self, x: Tensor) -> list[Tensor]:
        r"""Decompose fields into their wavelet coefficients.

        Arguments:
            x : Fields (B, C, Y, X).

        Returns:
            w : Coefficients of each scale j, (B, C, 4, Y / 2^(j+1), X / 2^(j+1)), from fine to coarse.
        """

        w = []
        for j in range(self.scales):
            w.append(self.level(x, j))
            x = w[-1][:, :, 0]

        return w

    def inverse(self, w: list[Tensor]) -> Tensor:
        r"""Reconstruct fields from their wavelet coefficients, the LL sub-band coming from the coarsest scale.

        Arguments:
            w : Coefficients of each scale, from fine to coarse, as returned by forward.

        Returns:
            x : Fields (B, C, Y, X).
        """

        x = self.inverse_level(w[-1], self.scales - 1)
        for j in reversed(range(self.scales - 1)):
            x = self.inverse_level(torch.cat([x[:, :, None], w[j][:, :, 1:]], dim=2), j)

        return x
