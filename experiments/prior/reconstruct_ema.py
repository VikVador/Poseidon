r"""Rebuild averages of the weights of any width from the power-average snapshots of a prior run (EDM2)."""

import argparse
import shutil
import torch

from pathlib import Path

from poseidon.config import PATH_MODELS
from poseidon.optimization import posthoc_coefficients


# fmt: off
#
def reconstruct_ema(run: str, stds: list[float], step: int | None = None) -> list[Path]:
    r"""Combine the snapshots of a run into averages of the given widths, saved next to its 'ema' folder.

    Arguments:
        run  : Folder of the run in PATH_MODELS, e.g. 'PRIOR_hc1024_hb8_ps8_hd256_unet__ABCD'.
        stds : Relative widths σ_rel of the averages to build, e.g. [0.02, 0.05, 0.10, 0.20].
        step : Last update of the averages, the last snapshot if None.

    Returns:
        paths : Folders of the averages, one per width, e.g. 'ema-0.050'.
    """

    # Snapshots are named '<update>-<width>', e.g. '00065536-0.050'
    folders   = sorted((PATH_MODELS / run / "snapshots").iterdir())
    snapshots = [(int(f.name.split("-")[0]), float(f.name.split("-")[1]), f) for f in folders]
    step      = max(s for s, _, _ in snapshots) if step is None else step
    snapshots = [(s, std, f) for s, std, f in snapshots if s <= step]

    # Security
    assert snapshots, f"ERROR - No snapshot before update {step} in {run}."
    assert any(s == step for s, _, _ in snapshots), f"ERROR - No snapshot at update {step}, the averages must end on one."

    paths = []
    for std in stds:
        coefficients = posthoc_coefficients([s for s, _, _ in snapshots], [w for _, w, _ in snapshots], step, std)

        # The weights are summed in float64 on the CPU, the coefficients alternating in sign and being large
        average = {}
        for coefficient, (_, _, folder) in zip(coefficients, snapshots, strict=True):
            state = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
            for name, value in state.items():
                if value.is_floating_point():
                    average[name] = average.get(name, 0) + coefficient * value.double()
                else:
                    average[name] = value

        path = PATH_MODELS / run / f"ema-{std:.3f}"
        path.mkdir(exist_ok=True)
        torch.save({name: value.float() if value.is_floating_point() else value for name, value in average.items()}, path / "model.pth")
        shutil.copyfile(snapshots[-1][2] / "config.yml", path / "config.yml")
        paths.append(path)
        print(f"σ_rel = {std:.3f} at update {step}: {len(snapshots)} snapshots, coefficients in [{coefficients.min():.2f}, {coefficients.max():.2f}]", flush=True)

    return paths


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Rebuild averages of the weights from the snapshots of a prior run.")
    parser.add_argument("--run", "-r", type=str, required=True, help="Folder of the run in PATH_MODELS.")
    parser.add_argument("--stds", "-s", type=float, nargs="+", default=[0.02, 0.05, 0.10, 0.15], help="Relative widths of the averages.")
    parser.add_argument("--step", type=int, default=None, help="Last update of the averages, the last snapshot if not given.")

    args = parser.parse_args()
    reconstruct_ema(args.run, args.stds, args.step)
