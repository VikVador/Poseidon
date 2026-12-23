import numpy as np
import pytest
import torch

# isort: split
from poseidon.diagnostics import HYPOXIA_THRESHOLDS, gather
from poseidon.diagnostics.metrics import add_bottom, summarize

M = 6
DAYS = ["2021-01-01", "2021-01-03", "2021-06-01", "2021-07-01", "2022-06-01"]


@pytest.fixture
def results(domain, monkeypatch, tmp_path):
    r"""Writes the summaries of small ensembles of the three compared experiments, next to a synthetic simulation."""
    grid, mask, _ = domain
    generator = torch.Generator().manual_seed(0)
    Y, X = mask.shape[-2:]
    states = {}
    for date in DAYS:
        state = 10 + torch.randn(129, Y, X, generator=generator)
        state[:32] = 80 + 25 * torch.randn(32, Y, X, generator=generator)
        states[date] = torch.where(mask, state, torch.nan)

    # One aberrant value, missing in the simulation only
    states["2021-06-01"][3, 10, 31] = torch.nan

    monkeypatch.setattr(gather, "load_grid", lambda: grid)
    monkeypatch.setattr(gather, "load_states", lambda dates: torch.stack([states[date] for date in dates]))

    members = {}
    for name in gather.COMPARED:
        for date in sorted({day[5:] for day in DAYS}) if name == "prior" else DAYS:
            days = [day for day in DAYS if day.endswith(date)]
            x = torch.nan_to_num(states[days[0]]) + 8 * torch.randn(M, 129, Y, X, generator=generator)
            members[name, date] = torch.where(mask, x, torch.nan)
            summary = summarize(torch.where(mask, x, 0.0), torch.stack([states[day] for day in days]))
            (tmp_path / name / date).mkdir(parents=True)
            np.savez(tmp_path / name / date / "summary.npz", truth=np.array(days), members=M, **summary)
    return tmp_path, states, members


def test_compute_scores_typical():
    r"""Determines if the scores match a hand computation."""
    scores = gather.compute_scores(np.array(3.0), np.array(1.0), np.array(4.0), np.array(10.0))
    assert np.isclose(scores["recall"], 3 / 4)
    assert np.isclose(scores["precision"], 3 / 4)
    assert np.isclose(scores["balanced_accuracy"], (3 / 4 + 5 / 6) / 2)
    assert np.isclose(scores["f1"], 3 / 4)


def test_compute_scores_undefined():
    r"""Determines if the precision is undefined when nothing is predicted, and the recall when nothing is hypoxic."""
    scores = gather.compute_scores(
        np.array([0.0, 0.0]), np.array([0.0, 2.0]), np.array([4.0, 0.0]), np.array([9.0, 9.0])
    )
    assert np.isnan(scores["precision"][0]) and scores["recall"][0] == 0
    assert np.isnan(scores["recall"][1]) and scores["precision"][1] == 0


def test_compute_crps_typical():
    r"""Determines if the fair score matches its definition, and the absolute error for a single member."""
    x, y = np.random.default_rng(0).normal(size=(5, 7)), np.zeros(7)
    pairs = np.abs(x[:, None] - x[None]).sum(axis=(0, 1))
    assert np.allclose(gather.compute_crps(x, y), np.abs(x).mean(axis=0) - pairs / (2 * 5 * 4))
    assert np.allclose(gather.compute_crps(x[:1], y), np.abs(x[0]))


def test_gather_skill_typical():
    r"""Determines if the seasons are the medians of the days, winter (January, February) and summer (June to September)."""
    comparison = {
        "dates": np.array(["2021-01-01", "2021-01-03", "2021-07-01", "2021-09-01"]),
        "mse": np.array([[1.0], [49.0], [4.0], [100.0]]),
        "variance": np.array([[9.0], [16.0], [4.0], [100.0]]),
    }
    values = gather.gather_skill([comparison])["values"]
    assert np.allclose(values[0, 0, 0, :, 0], [4, 6])
    assert np.allclose(values[0, 1, 0, :, 0], [3.5, 6])
    assert np.allclose(values[0, 2, 0, :, 0], [(3 + 4 / 7) / 2, 1])
    assert np.allclose(values[1:, 0, 0, 0, 0], [2.5, 5.5])


def test_compare_typical(results, domain):
    r"""Determines if the errors, the spread and the pooled counts match the members themselves."""
    root, states, members = results
    grid, mask, _ = domain
    comparison = gather.compare("posterior-y", root)
    assert comparison["dates"].tolist() == DAYS

    # Oxygen of the first level, on the first day
    x, truth = members["posterior-y", DAYS[0]][:, 0][:, mask[0]], states[DAYS[0]][0][mask[0]]
    assert np.isclose(comparison["mse"][0, 0], (x.mean(dim=0) - truth).square().mean(), rtol=1e-4)
    assert np.isclose(comparison["variance"][0, 0], (M + 1) / M * x.var(dim=0).mean(), rtol=1e-4)

    shelf = torch.as_tensor(grid["seafloor"] <= 150)
    for d, date in enumerate(DAYS):
        x, truth = add_bottom(members["posterior-y", date][:, :32]), add_bottom(states[date][:32])
        for t in [0, 4]:
            below = torch.stack([x.mean(dim=0) < HYPOXIA_THRESHOLDS[t], x.mean(dim=0) < 0])
            member = (x < HYPOXIA_THRESHOLDS[t]).float().mean(dim=0)
            for g, region in enumerate([torch.ones_like(shelf), shelf]):
                hit = (truth < 63) & region
                miss = (truth >= 63) & region
                tp, fp, positive, cells = comparison["counts"][d, :, :, g, t]
                assert np.allclose(tp[0], (below[0] & hit).sum(dim=(1, 2)))
                assert np.allclose(fp[0], (below[0] & miss).sum(dim=(1, 2)))
                assert np.allclose(tp[1], (member * hit).sum(dim=(1, 2)), rtol=1e-5)
                assert np.allclose(fp[1], (member * miss).sum(dim=(1, 2)), rtol=1e-5)
                assert np.allclose(positive[0], hit.sum(dim=(1, 2)))
                assert np.allclose(cells[0], (hit | miss).sum(dim=(1, 2)))


def test_compare_prior(results):
    r"""Determines if the prior is compared with the same day of both test years."""
    comparison = gather.compare("prior", results[0])
    assert comparison["dates"].tolist() == DAYS


def test_gather_detection_pooled(domain, monkeypatch):
    r"""Determines if the counts are summed before the ratios, over the summer only, and the best threshold is found."""
    monkeypatch.setattr(gather, "load_grid", lambda: domain[0])
    counts = np.zeros((3, 4, 2, 2, 9, 33))
    counts[:, 2], counts[:, 3] = 10, 100
    counts[0] = 50
    counts[1, 0], counts[1, 1] = 1, 0
    counts[2, 0], counts[2, 1] = 3, 12
    counts[1:, 0, 1, :, 4] = 9
    comparison = {"dates": np.array(["2021-01-01", "2021-06-01", "2021-09-01"]), "counts": counts}

    scores = gather.gather_detection([comparison] * 3)
    assert np.allclose(scores["precision"][0, 0, 0, 0, 0], 4 / 16)
    assert np.allclose(scores["recall"][0, 0, 0, 0, 0], 4 / 20)
    assert (scores["rule"], scores["threshold"]) == (1, 4)

    # The main numbers only use the levels above 80 m, the counts of the others must not matter
    deep = np.append(domain[0]["depth"] > 80, True)
    counts[..., deep] = 1000
    assert np.allclose(gather.gather_detection([comparison] * 3)["main_precision"][0, 0, 0, 0], 4 / 16)


def test_gather_maps_typical(results, domain):
    r"""Determines if the monthly density only counts the valid cells, and the precision is undefined on land."""
    root, states, _ = results
    grid, mask, _ = domain
    maps = gather.gather_maps([gather.compare(name, root) for name in gather.COMPARED])

    kept = torch.as_tensor(grid["depth"] <= 25)
    june = torch.stack([states["2021-06-01"][:32][kept], states["2022-06-01"][:32][kept]])
    expected = 100 * (june < 63).sum(dim=(0, 1)) / june.isfinite().sum(dim=(0, 1))
    assert np.allclose(maps["density"][0], expected, equal_nan=True)
    assert np.isnan(maps["density"][0][~mask[0].numpy()]).all()
    assert np.isnan(maps["density"][2]).all()
    assert np.isnan(maps["precision"][:, 0][..., ~mask[0].numpy()]).all()


def test_gather_bottom_typical(results, domain):
    r"""Determines if the bottom maps are empty where the seafloor is deeper than the last level."""
    root, states, _ = results
    grid, mask, _ = domain
    comparisons = [gather.compare(name, root) for name in gather.COMPARED]
    bottom = gather.gather_bottom(comparisons)
    summer = torch.stack([add_bottom(states[date][:32])[32] for date in DAYS[2:]])
    assert np.allclose(
        bottom["simulation"],
        100 * (summer < 63).float().nanmean(dim=0).where(summer.isfinite().any(dim=0), torch.nan),
        equal_nan=True,
    )
    assert np.isnan(bottom["simulation"][grid["seafloor"] > 126]).all()
    assert bottom["balanced_accuracy"].shape == (3, 2, 9, 2)


def test_gather_simulation_typical(domain, monkeypatch):
    r"""Determines if the periods, the distances and the climatology come from the right years."""
    _, mask, _ = domain
    dates = {
        f"{year}-{day}": ("training" if year < 2018 else "other", 0)
        for year in [1998, 1999, 2018, 2021]
        for day in ["01-01", "07-01"]
    }

    def states(days):
        values = [
            {"1998": 1.0, "1999": 3.0, "2018": 5.0, "2021": 70.0}[day[:4]] + 60 * (day[5:7] == "07") for day in days
        ]
        return torch.stack([torch.where(mask, value, torch.nan) for value in values])

    profiles = {"date": np.array(["2021-01-02", "2021-06-28"]), "row": np.array([5, 6]), "column": np.array([31, 30])}

    def select(date):
        index = np.array([0 if date == "01-01" else 1])
        return {"index": index, "row": profiles["row"][index], "column": profiles["column"][index]}

    monkeypatch.setattr(gather, "load_dates", lambda: dates)
    monkeypatch.setattr(gather, "load_states", states)
    monkeypatch.setattr(gather, "load_profiles", lambda: profiles)
    monkeypatch.setattr(gather, "select_profiles", select)
    simulation = gather.gather_simulation(["01-01", "07-01"], device="cpu")

    sea = mask[0].numpy()
    assert np.allclose(simulation["seasons"][0, 0, 0][sea], 2)
    assert np.allclose(simulation["seasons"][0, 2, 0][sea], 62)
    assert np.allclose(simulation["seasons"][2, 0, 3][sea], 70)
    assert np.allclose(simulation["seasons"][1, 0, 0][sea], 5) and np.isnan(simulation["seasons"][1, 1]).all()
    assert np.isnan(simulation["seasons"][0, 0, 0][~sea]).all()
    assert np.isclose(np.nanmax(simulation["bottom_hypoxic"][0]), 50)
    assert np.allclose(simulation["climatology"][0, 0][np.isfinite(simulation["climatology"][0, 0])], 2)
    assert np.allclose(simulation["climatology"][1, 2][np.isfinite(simulation["climatology"][1, 2])], 62)

    # Both years differ by 2, the standard deviation of the first channel is 1
    assert np.allclose(simulation["wasserstein"][:, 0, 0], 2)


def test_gather_prior_typical(tmp_path):
    r"""Determines if the distances of the days become quartiles per season."""
    C, K = 129, 5
    simulation = {
        "dates": np.array(["01-01", "01-03", "01-05", "07-01"]),
        "wasserstein": np.ones((4, 2, C), dtype=np.float32),
        "spectra": np.ones((4, C, K), dtype=np.float32),
        "wavelengths": np.arange(K),
        "seasons": np.zeros((3, 4, 4, 2, 2), dtype=np.float32),
    }
    for i, date in enumerate(simulation["dates"]):
        (tmp_path / "prior" / date).mkdir(parents=True)
        np.savez(
            tmp_path / "prior" / date / "summary.npz",
            mean=np.full((C, 2, 2), i, dtype=np.float32),
            wasserstein=np.full(C, i),
            spectra=np.full((C, K), i),
        )
    files = gather.gather_prior(simulation, tmp_path)
    assert np.allclose(files["seasons"]["prior"][0], 1) and np.allclose(files["seasons"]["prior"][2], 3)
    assert np.isnan(files["seasons"]["prior"][1]).all()
    assert np.allclose(files["distributions"]["wasserstein"][:, 2, 0, 0], [0.5, 1, 1.5])
    assert np.allclose(files["distributions"]["wasserstein"][:, 0, 0], 1)
    assert np.allclose(files["distributions"]["spectra"][:, 0, 0, 0], [1, 1])


def test_gather_profiles_common(domain, monkeypatch, tmp_path):
    r"""Determines if the errors only use the measurements that every estimate covers."""
    P = 2
    measured = np.full((P, 32), np.nan, dtype=np.float32)
    measured[:, :3] = 10
    profiles = {"date": np.array(["2021-07-01", "2021-07-03"]), "row": np.array([5, 6]), "column": np.array([31, 30])}
    profiles.update({name: measured for name in ["DOX", "vosaline", "votemper"]})
    state = torch.full((1, 129, 24, 32), 12.0)
    monkeypatch.setattr(gather, "load_profiles", lambda: profiles)
    monkeypatch.setattr(gather, "load_dates", lambda: {"2021-07-01": 0, "2021-07-03": 0})
    monkeypatch.setattr(gather, "load_states", lambda dates: state)

    for name in gather.PROFILED:
        for i, date in enumerate(["07-01", "07-03"] if name == "prior" else profiles["date"]):
            columns = np.stack([np.full((4, 32), value, dtype=np.float32) for value in [9, 11, 13]])[None]

            # The second profile of one posterior has no estimate at the first level
            if name == "posterior-L3" and i == 1:
                columns[..., 0] = np.nan
            (tmp_path / name / date).mkdir(parents=True)
            observed = np.array([] if name == "prior" else ["CHL", "ssh"])
            np.savez(tmp_path / name / date / "summary.npz", columns=columns, profile=np.array([i]), observed=observed)

    climatology = np.full((P, 4, 32), 13.0, dtype=np.float32)
    files = gather.gather_profiles({"climatology": climatology}, tmp_path)
    assert files["count"][0, :4].tolist() == [1, 2, 2, 0]
    assert np.allclose(files["main_rmse"][:, 0], [3, 2, 1, 1, 1])
    assert np.allclose(files["main_crps"][:, 0], [3, 2, *[5 / 3 - 4 / 3] * 3])
    assert np.isnan(files["rmse"][0, 0, 3])
    assert files["observed"][:, 0].tolist() == [[False] * 4, [True, False, False, True], [True, False, False, True]]


def test_compare_missing(results):
    r"""Determines if an experiment without any ensemble gives undefined scores rather than an error."""
    root, _, _ = results
    (root / "prior").rename(root / "other")
    comparisons = [gather.compare(name, root) for name in gather.COMPARED]
    assert len(comparisons[0]["dates"]) == 0
    values = gather.gather_skill(comparisons)["values"]
    assert np.isnan(values[:, :, 0]).all() and np.isfinite(values[:, :, 1, 0, 0]).all()
    detection = gather.gather_detection(comparisons)
    assert np.isnan(detection["main_recall"][0]).all() and np.isfinite(detection["main_recall"][1]).all()
    assert np.isnan(gather.gather_maps(comparisons)["precision"][0]).all()
    assert np.isnan(gather.gather_bottom(comparisons)["balanced_accuracy"][0]).all()
