r"""Launch the ensembles of an experiment: one job per date."""

import argparse

from dawgz import job, schedule

# isort: split
from poseidon.config import PATH_RESULTS
from poseidon.diagnostics.ensemble import list_dates, run_ensemble
from poseidon.training.tools import load_configuration

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the ensembles of an experiment, one job per date.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the .yml file of the experiment.")
    parser.add_argument("--dates", "-d", type=str, nargs="*", help="Only these dates, e.g. to test the experiment.")
    parser.add_argument("--dry", action="store_true", help="Only print the number of jobs to launch.")
    parser.add_argument("--backend", "-b", type=str, default="slurm", choices=["slurm", "async"])
    args = parser.parse_args()

    for config in load_configuration(args.config):
        experiment, cluster = config["Experiment"], config["Cluster"]

        # A date already done is not launched again
        dates = args.dates or list_dates(experiment["observations"])
        dates = [d for d in dates if not (PATH_RESULTS / experiment["name"] / d / "summary.npz").exists()]
        print(f"{experiment['name']}: {len(dates)} jobs.")
        if args.dry or not dates:
            continue

        @job(array=len(dates), name=experiment["name"], **cluster)
        def generating(i: int, dates: list = dates, experiment: dict = experiment) -> None:
            run_ensemble(date=dates[i], **experiment)

        schedule(generating, name=f"POS-{experiment['name']}", backend=args.backend, export="ALL")
