r"""Reading of the checkpoints, and start of a larger denoiser from the weights of a smaller one."""

__all__ = [
    "load_checkpoint",
    "upgrade_checkpoint",
    "warm_start",
]

import re
import torch
import torch.nn as nn

from azula.nn.dit import DiTBlock
from azula.nn.unet import UNetBlock
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.tools import load_config
from torch import Tensor
from typing import Any


def load_checkpoint(
    path: Path, device: torch.device | str = "cpu"
) -> tuple[dict[str, Any], dict[str, Tensor]]:
    r"""Load the configuration and the weights of a checkpoint of the denoiser.

    Arguments:
        path   : Folder of the checkpoint.
        device : Device of the weights.

    Returns:
        config : Keyword arguments of create_denoiser.
        state  : Weights of the denoiser.
    """

    config = OmegaConf.to_container(load_config(path))
    state = torch.load(Path(path) / "model.pth", map_location=device, weights_only=True)

    return upgrade_checkpoint(config, state)


def upgrade_checkpoint(
    config: dict[str, Any], state: dict[str, Tensor]
) -> tuple[dict[str, Any], dict[str, Tensor]]:
    r"""Rename the weights of the first checkpoints, whose head was a U-Net of a single level.

    Arguments:
        config : Keyword arguments of create_denoiser when the checkpoint was saved.
        state  : Weights of the denoiser.

    Returns:
        config : Keyword arguments of create_denoiser.
        state  : Weights of the denoiser, under their current names.
    """

    if "head_kernel_size" in config:
        return config, state

    # The blocks of the descent and of the ascent of a single level followed each other, without any skip connection
    blocks = config["head_blocks"]
    config = config | {
        "head_blocks": 2 * blocks,
        "head_kernel_size": 3,
        "encoder_blocks": [config["encoder_blocks"]] * len(config["encoder_channels"]),
    }

    def rename(name: str) -> str:
        r"""Give the current name of a weight.

        Arguments:
            name : Name of the weight in the checkpoint.

        Returns:
            name : Name of the weight in the denoiser.
        """

        match = re.match(r"(.*head\.)(descent|ascent)\.0\.(\d+)\.(.*)", name)
        if match is None:
            return name
        head, side, index, weight = match.groups()

        return f"{head}blocks.{int(index) + (blocks if side == 'ascent' else 0)}.{weight}"

    return config, {rename(name): value for name, value in state.items()}


@torch.no_grad()
def warm_start(denoiser: nn.Module, state: dict[str, Tensor]) -> int:
    r"""Start a denoiser from the weights of a smaller one, with the same output apart from the head.

    Arguments:
        denoiser : Denoiser to start, freshly initialized, whose last level of the U-Net may have more channels.
        state    : Weights of the smaller denoiser, from load_checkpoint.

    Returns:
        copied : Number of values taken from the smaller denoiser.
    """

    # Security
    assert len(denoiser.backbone.unet.descent) == 2, (
        "ERROR - Only a U-Net of two levels is supported."
    )

    unet, vit, copied = denoiser.backbone.unet, denoiser.backbone.unet.bottleneck, 0
    for name, p in denoiser.named_parameters():
        if name not in state:
            continue
        value = state[name].to(p)
        copied += value.numel()

        # Modulation (scale, shift, gate) of a wider block: the new channels being 0, the normalization multiplies the
        # old ones by a ratio that the scale undoes, and the gate keeps the new ones at 0
        if "ada_zero" in name and p.shape != value.shape:
            p, value = p.unflatten(0, (3, -1)), value.unflatten(0, (3, -1))
            n = value.shape[1]
            ratio = (p.shape[1] / n) ** 0.5
            p[:, :n] = value
            p[0, :n] /= ratio
            if name.endswith("bias"):
                p[0, :n] += 1 / ratio - 1
            p[2, n:] = 0
            continue

        # The old outputs ignore the new inputs and the new border of the kernel, while the new outputs keep their
        # initialization, since they would never learn if both their inputs and their readers were 0
        p[: len(value)] = 0
        centre = [
            slice((k - s) // 2, (k + s) // 2)
            for k, s in zip(p.shape[2:], value.shape[2:], strict=True)
        ]
        p[(*(slice(n) for n in value.shape[:2]), *centre)] = value

    # The new blocks start as the identity, their gates being closed
    for name, module in denoiser.named_modules():
        if isinstance(module, UNetBlock | DiTBlock) and f"{name}.ada_zero.0.weight" not in state:
            for p in module.ada_zero[0].parameters():
                p.unflatten(0, (3 if isinstance(module, UNetBlock) else 6, -1))[2::3] = 0

    # The new channels of the last level of the U-Net start at 0, which its first level then reads after a normalization
    down, merge = unet.descent[-1][1], unet.ascent[1][0]
    old, new = len(state["backbone.unet.descent.1.1.weight"]), down.out_channels
    if new > old:
        for p in (*down.parameters(), *vit.out_proj.parameters()):
            p[len(p) * old // new :] = 0
        merge.weight[:, -new : old - new] *= (old / new) ** 0.5

    return copied
