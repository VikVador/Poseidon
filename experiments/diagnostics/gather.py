r"""Gather the summaries of the ensembles into the numbers of the figures, one job per part."""

import argparse
import time

from dawgz import job, schedule
from pathlib import Path

# isort: split
from poseidon.config import PATH_RESULTS
from poseidon.diagnostics.gather import gather, gather_simulation, save
from poseidon.training.tools import assert_repository

ROOT = Path(__file__).resolve().parents[2]

PARTS = ["comparison", "prior", "profiles"]

# fmt: off
GPU = {"partition": "gpu",    "cpus": 4, "gpus": 1, "ram": "32GB", "time": "01:00:00"}
CPU = {"partition": "shared", "cpus": 4,            "ram": "32GB", "time": "02:00:00"}
# fmt: on

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gather the summaries of the ensembles.")
    parser.add_argument("--account", "-a", type=str, default="bsmfc")
    parser.add_argument("--root", "-r", type=Path, default=PATH_RESULTS, help="Folder of the results.")
    parser.add_argument("--parts", "-p", nargs="*", default=PARTS, choices=PARTS, help="What to gather.")
    parser.add_argument("--backend", "-b", type=str, default="slurm", choices=["slurm", "async"])
    args = parser.parse_args()
    root, parts = args.root, args.parts
    assert_repository(ROOT)

    @job(name="diag-simulation", account=args.account, **GPU)
    def simulating() -> None:
        r"""Compute what only depends on the simulation."""
        assert_repository(ROOT)
        save("simulation", gather_simulation(), root)

    @job(name="diag-gather", array=len(parts), account=args.account, **CPU)
    def gathering(i: int) -> None:
        r"""Gather the i-th part of the results."""
        assert_repository(ROOT)
        start = time.time()
        print(gather([parts[i]], root), f"{(time.time() - start) / 60:.1f} min")

    # The simulation is only needed once, and never by the comparison
    if parts != ["comparison"] and not (root / "gathered" / "simulation.npz").exists():
        gathering.after(simulating)

    schedule(
        gathering,
        name="POS-GATHER",
        backend=args.backend,
        export="ALL",
        env=[f"export PYTHONPATH={ROOT}"],
    )
