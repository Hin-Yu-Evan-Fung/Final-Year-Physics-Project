"""Independent-seed statistics and the local batch runner."""

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from hpmc.tmmc import TMMCConfig
from hpmc.tmmc_ensemble import average_runs, save_average

ROOT = Path(__file__).resolve().parents[1]


def write_run(base, folder_seed, history, **changes):
    folder = base / f"seed_{folder_seed}"
    folder.mkdir(parents=True, exist_ok=True)
    fields = dict(n_particles=216, radius=.5, packing_fraction=.5759457248832629,
                  nx=6, ny=6, nz=6, min_M=-130, max_M=130, lattice_a="fcc", lattice_b="hcp",
                  requested_bias_method="least_squares", adapt_production_bias=False,
                  bias_update_interval=10, equilibration_sweeps=100, production_sweeps=30,
                  entropy_estimator="cumulative collection matrix", seed=folder_seed,
                  sampled_sweeps=np.array([10, 20, 30]), delta_s_history=np.asarray(history), training_sweeps=1000)
    fields.update(changes)
    path = folder / "fcc_hcp_free_energy_results.npz"
    np.savez_compressed(path, **fields)
    return path


def test_mean_sem_and_exports(tmp_path):
    files = [write_run(tmp_path, seed, np.array([1., 2., 3.]) * seed) for seed in [1, 2, 3]]
    result = average_runs(files)
    np.testing.assert_allclose(result["mean_delta_s_history"], [2, 4, 6])
    np.testing.assert_allclose(result["std_delta_s_history"], [1, 2, 3])
    np.testing.assert_allclose(result["sem_delta_s_history"], np.array([1, 2, 3]) / np.sqrt(3))
    summary = save_average(result, tmp_path / "ensemble")
    assert summary["final_mean"] == -600000
    assert summary["final_sem"] == pytest.approx(300000 / np.sqrt(3))
    with np.load(tmp_path / "ensemble/entropy_mean.npz", allow_pickle=False) as saved:
        assert saved["per_seed_delta_s_history"].shape == (3, 3)
    table = np.loadtxt(tmp_path / "ensemble/entropy_mean.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(table[:, 4], [-200000, -400000, -600000])
    assert (tmp_path / "ensemble/entropy_mean.png").exists()
    assert (tmp_path / "ensemble/entropy_mean.pdf").exists()


@pytest.mark.parametrize("changes, message", [
    ({"seed": 1}, "Duplicate seed"),
    ({"production_sweeps": 40}, "incomplete"),
    ({"packing_fraction": .6}, "incompatible"),
    ({"sampled_sweeps": np.array([5, 20, 30])}, "checkpoints differ"),
    ({"delta_s_history": [1., np.nan, 3.]}, "finite"),
    ({"entropy_estimator": "production collection matrix"}, "cumulative"),
])
def test_bad_ensembles_are_rejected(tmp_path, changes, message):
    first = write_run(tmp_path, 1, [1., 2., 3.])
    second = write_run(tmp_path, 2, [2., 3., 4.], **changes)
    with pytest.raises(ValueError, match=message):
        average_runs([first, second])


def test_local_runner_two_real_runs_and_average(tmp_path):
    config = TMMCConfig()
    config.system.rho = .3 / (np.sqrt(2) * (4 / 3) * np.pi * .5**3)
    config.training.min_m, config.training.max_m = -1, 1
    config.training.sweeps_per_batch = 20
    config.training.batches = 300
    config.training.convergence_window = 10
    config.training.bias_tolerance = 20
    config.training.min_recent_attempts = 1
    config.training.min_recent_round_trips = 1
    config.production.sweeps = 5999
    config.production.equilibration_sweeps = 2
    config.production.bias_update_interval = 2000
    config.production.entropy_block_sweeps = 2000
    source = tmp_path / "input.json"
    source.write_text(json.dumps(asdict(config)))
    base = tmp_path / "batch"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_tmmc_ensemble.py"), "--config", str(source),
         "--outdir", str(base), "--runs", "2", "--first-seed", "7", "--workers", "2"],
        capture_output=True, text=True, timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((base / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert all(row["status"] == "complete" for row in manifest["runs"].values())
    assert (base / "ensemble/entropy_mean.png").exists()
    assert not list(base.glob("seed_*/convergence_sweep_*.png"))
    with np.load(base / "ensemble/entropy_mean.npz") as summary:
        histories = []
        for seed in [7, 8]:
            with np.load(base / f"seed_{seed}/fcc_hcp_free_energy_results.npz") as result:
                histories.append(result["delta_s_history"])
        np.testing.assert_allclose(summary["mean_delta_s_history"], np.mean(histories, axis=0))
