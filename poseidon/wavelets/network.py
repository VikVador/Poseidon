r"""Velocity network of the wavelet flow: the azula U-Net, fed and read at every wavelet scale."""

import torch
import torch.nn as nn

from azula.nn.layers import ConvNd, RMSNorm, SineEncoding
from azula.nn.unet import UNet, UNetBlock
from einops.layers.torch import Rearrange
from torch import Tensor


class VelocityHead(nn.Module):
    r"""Creates the output of one scale: a modulated normalization, then a convolution to the velocity.

    Arguments:
        channels     : Channels of the features at this scale.
        out_channels : Channels of the velocity, 4 sub-bands times the channels of the state.
        mod_features : Features of the modulation vector.
    """

    def __init__(self, channels: int, out_channels: int, mod_features: int) -> None:
        super().__init__()

        self.norm = RMSNorm(dim=-3)
        self.ada = nn.Sequential(
            nn.Linear(mod_features, 2 * channels), Rearrange("... (n C) -> n ... C 1 1", n=2)
        )
        self.ada[0].weight.data.mul_(1e-2)
        self.ada[0].bias.data.zero_()
        self.proj = ConvNd(channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor, mod: Tensor) -> Tensor:
        a, b = self.ada(mod)
        return self.proj((a + 1) * self.norm(x) + b)


class WaveletUNet(UNet):
    r"""Creates the U-Net predicting the velocity of every wavelet scale (Figure S1 of the paper).

    The level j of the U-Net works at the resolution of the wavelet scale j. A stem projects the coefficients of the
    current state and the interpolant of each scale, and adds them to the features of its level after the
    downsampling; a head reads the velocity of each scale in the ascent, before the upsampling.

    Arguments:
        channels     : Channels C of the state (variables times levels).
        scales       : Number of wavelet scales J, at most the number of levels of the U-Net.
        mod_features : Features of the modulation vector, sum of the embeddings of the flow time and the date.
        hid_channels : Channels of each level of the U-Net.
        hid_blocks   : Residual blocks of each level of the U-Net.
        upsampling   : Interpolation of the ascent, 'nearest' (azula) or 'bilinear' (as the paper).
        stem_norm    : Whether to normalize the stems of the coarser scales before adding them to the features.
    """

    def __init__(
        self,
        channels: int,
        scales: int,
        mod_features: int = 256,
        hid_channels: tuple[int, ...] = (512, 512, 512, 768),
        hid_blocks: tuple[int, ...] = (2, 2, 2, 2),
        upsampling: str = "nearest",
        stem_norm: bool = False,
    ) -> None:
        # Security
        assert scales <= len(hid_channels), (
            f"ERROR - scales ({scales}) must be <= the levels ({len(hid_channels)})."
        )

        super().__init__(
            4 * channels,
            4 * channels,
            mod_features=mod_features,
            hid_channels=hid_channels,
            hid_blocks=hid_blocks,
        )

        self.scales = scales
        # A nearest upsampling copies each coarse cell into 2 x 2 blocks, of 8 to 16 pixels at the coarse scales
        for module in self.modules():
            if isinstance(module, nn.Upsample):
                module.mode = upsampling
        # The coarse coefficients are up to 2^j times larger than the fields, their stems are normalized if asked
        self.stem_norm = RMSNorm(dim=-3) if stem_norm else nn.Identity()
        coefficients = 4 * channels
        # The stems replace the input projection of the azula U-Net, the heads its output projection
        del self.in_proj, self.out_proj, self.out_norm, self.out_ada_zero
        self.stems = nn.ModuleList([
            ConvNd(2 * coefficients, hid_channels[j], kernel_size=3, padding=1)
            for j in range(scales)
        ])
        self.heads = nn.ModuleList([
            VelocityHead(hid_channels[j], coefficients, mod_features) for j in range(scales)
        ])
        self.embedding_time = nn.Sequential(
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

    def forward(
        self, current: list[Tensor], interpolant: list[Tensor], tau: Tensor, date: Tensor
    ) -> list[Tensor]:
        r"""Predict the velocity of every scale.

        Arguments:
            current     : Coefficients of the current state at each scale j, (B, 4C, Y_j, X_j).
            interpolant : Interpolant between the noise and the next state at each scale j, (B, 4C, Y_j, X_j).
            tau         : Flow time in [0, 1] (B,).
            date        : Sin/cos of the progress of the year of the current state (B, 2).

        Returns:
            velocity : Velocity of each scale j, (B, 4C, Y_j, X_j).
        """

        mod = self.embedding_time(tau) + self.embedding_date(date.to(tau))
        stems = [
            stem(torch.cat([c, i], dim=1))
            for stem, c, i in zip(self.stems, current, interpolant, strict=True)
        ]

        x, memory = stems[0], []
        for level, blocks in enumerate(self.descent):
            for block in blocks:
                x = block(x, mod) if isinstance(block, UNetBlock) else block(x)
                # The coefficients of the scale enter right after the downsampling to its resolution
                if level > 0 and level < self.scales and isinstance(block, nn.Conv2d):
                    x = x + self.stem_norm(stems[level])
            memory.append(x)
        memory[-1] = None

        velocity = [None] * self.scales
        for k, blocks in enumerate(self.ascent):
            level = len(self.ascent) - 1 - k
            y = memory.pop()
            if y is not None:
                x = torch.cat((y, x), dim=1)
            for block in blocks:
                # The velocity of the scale is read before the upsampling to the next finer level
                if isinstance(block, nn.Upsample) and level < self.scales:
                    velocity[level] = self.heads[level](x, mod)
                x = block(x, mod) if isinstance(block, UNetBlock) else block(x)
            if level == 0:
                velocity[0] = self.heads[0](x, mod)

        return velocity
