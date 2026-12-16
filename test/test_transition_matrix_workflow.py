"""TMMC wrapper configuration, lifecycle, CLI and numerical estimators."""

import contextlib
from dataclasses import asdict
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import hpmc
from hpmc import tmmc
from hpmc.tmmc import OutputConfig, ProductionConfig, SystemConfig, TMMCConfig, TrainingConfig


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "transition_matrix.py"


def short_config(production_sweeps=5999, max_batches=100, adaptive=False):
    # Relaxed stopping checks exercise stage transitions, not scientific convergence.
    conversion = np.sqrt(2) * (4 / 3) * np.pi * 0.5**3
    return TMMCConfig(
        system=SystemConfig(rho=0.3 / conversion),
        training=TrainingConfig(min_m=-1, max_m=1, sweeps_per_batch=20,
                                batches=max_batches, convergence_window=10,
                                bias_tolerance=20.0, min_recent_attempts=1,
                                min_recent_round_trips=1),
        production=ProductionConfig(sweeps=production_sweeps, equilibration_sweeps=2,
                                    bias_update_interval=2000, entropy_block_sweeps=2000,
                                    adapt_bias=adaptive),
        output=OutputConfig(print_int=10, plot_interval=4000, min_e=40, max_e=160),
    )


def run_short_simulation(tmp_path, production_sweeps=5999, max_batches=100, adaptive=False):
    config = short_config(production_sweeps, max_batches, adaptive)
    output = io.StringIO()
    with patch("hpmc.LSMCEngine", wraps=hpmc.LSMCEngine) as engine_factory:
        with contextlib.redirect_stdout(output):
            outdir = tmmc.run_tmmc(7, tmp_path, config)
        assert engine_factory.call_count == 1, "Training and measurement must share one engine"
    return SimpleNamespace(stdout=output.getvalue()), outdir, outdir / "converged_bias.npz"


@pytest.mark.parametrize("adaptive", [False, True])
def test_same_engine_counts_and_cumulative_estimator(tmp_path, adaptive):
    _, outdir, checkpoint = run_short_simulation(tmp_path, adaptive=adaptive)
    with np.load(checkpoint) as training, np.load(outdir / "fcc_hcp_free_energy_results.npz") as result:
        assert np.all(result["collection"] >= training["collection"])
        assert result["collection"].sum() == training["collection"].sum() + 6001 * 216
        assert result["production_collection"].sum() == 5999 * 216
        np.testing.assert_array_equal(result["production_collection"], result["collection"] - result["production_baseline"])
        assert result["histogram"].sum() == 5999
        assert str(result["entropy_estimator"]) == "cumulative collection matrix"
        np.testing.assert_array_equal(result["sampled_sweeps"], [2000, 4000, 5999])
        np.testing.assert_array_equal(result["bias_update_sweeps"], [2000, 4000] if adaptive else [])
        assert str(result["requested_bias_method"]) == "least_squares"
        if not adaptive:
            np.testing.assert_array_equal(result["bias_weights"], training["bias_weights"])
        helpers = load_matrix_helpers()
        expected_entropy, expected_log_p = helpers["measured_entropy"](result["collection"], -1, 216)
        np.testing.assert_allclose(result["log_probabilities"], expected_log_p, atol=1e-12)
        assert result["delta_s_over_kB"] == pytest.approx(expected_entropy)
        assert result["delta_s_history"][-1] == result["delta_s_over_kB"]
        np.testing.assert_array_equal(result["delta_s_history"], result["cumulative_delta_s_history"])
        production_entropy, production_log_p = helpers["measured_entropy"](result["production_collection"], -1, 216)
        assert result["production_delta_s_history"][-1] == pytest.approx(production_entropy)
        np.testing.assert_allclose(result["production_log_probabilities"], production_log_p)
        assert str(result["probability_method"]) == "weighted least squares"
        np.testing.assert_array_equal(result["block_lengths"], [2000, 2000, 1999])
        np.testing.assert_array_equal(result["block_collections"].sum(axis=0), result["production_collection"])
        for block, estimate in zip(result["block_collections"], result["block_delta_s"]):
            try:
                expected_block, _ = helpers["measured_entropy"](block, -1, 216)
            except RuntimeError:
                assert np.isnan(estimate)
            else:
                assert estimate == pytest.approx(expected_block)
        if np.all(np.isfinite(result["block_delta_s"][:2])):
            assert result["block_standard_error"] == pytest.approx(np.std(result["block_delta_s"][:2], ddof=1) / np.sqrt(2))
        else:
            assert np.isnan(result["block_standard_error"])
        if adaptive:
            assert np.all(np.isnan(result["histogram_delta_s_history"]))
        else:
            assert result["histogram_delta_s_history"][-1] == pytest.approx(
                helpers["entropy_from_histogram"](result["histogram"], result["bias_weights"], 216))
    assert (outdir / "fcc_hcp_free_energy.png").exists()
    assert not list(outdir.glob("convergence_sweep_*.png"))
    saved_config = json.loads((outdir / "config.json").read_text())
    assert saved_config["seed"] == 7
    assert saved_config["production"]["sweeps"] == 5999
    assert saved_config["production"]["adapt_bias"] is adaptive
    assert saved_config["output"]["min_e"] == 40
    assert (outdir / "final_bias.png").exists()


def test_train_only_does_not_start_measurement(tmp_path):
    _, outdir, checkpoint = run_short_simulation(tmp_path, production_sweeps=0)
    assert checkpoint.exists()
    assert not (outdir / "fcc_hcp_free_energy_results.npz").exists()


def test_measurement_waits_for_training_stopping_checks(tmp_path):
    completed, outdir, checkpoint = run_short_simulation(tmp_path, max_batches=1)
    assert "Run ended without meeting the convergence checks" in completed.stdout
    assert not checkpoint.exists()
    assert not (outdir / "fcc_hcp_free_energy_results.npz").exists()


def load_matrix_helpers():
    return vars(tmmc)


def test_collection_matrix_with_known_equilibrium_phase_ratio():
    helpers = load_matrix_helpers()
    # Symmetric flows give p(M) proportional to row totals [100, 200, 300].
    # Thus FCC = 100 + 200/2; HCP = 300 + 200/2; HCP/FCC = 2.
    collection = np.array([[80., 20., 0.], [20., 150., 30.], [0., 30., 270.]])
    log_p, _, _ = helpers["calculate_bias"](collection, np.zeros(3), np.zeros(3, bool))
    entropy = helpers["entropy_from_log_probabilities"](log_p, -1, 216)
    assert entropy == pytest.approx(np.log(2.0) / 216)


def test_entropy_splits_gateway_and_supports_tiny_log_probabilities():
    entropy = load_matrix_helpers()["entropy_from_log_probabilities"]
    assert entropy(np.log([0.6, 0.2, 0.2]), -1, 216) == pytest.approx(np.log(0.3 / 0.7) / 216)
    assert entropy(np.log([0.1, 0.2, 0.4, 0.2, 0.1]), -2, 216) == pytest.approx(0.0, abs=1e-15)
    log_weights = np.array([-1000., -1002., -1001.])
    p_fcc = 1 + 0.5 * np.exp(-2)
    p_hcp = np.exp(-1) + 0.5 * np.exp(-2)
    expected = np.log(p_hcp / p_fcc) / 216
    assert entropy(log_weights, -1, 216) == pytest.approx(expected)
    assert entropy(log_weights + 10_000, -1, 216) == pytest.approx(expected)


@pytest.mark.parametrize("log_p, min_m, particles", [
    ([0., np.nan, 0.], -1, 216), ([0., np.inf, 0.], -1, 216),
    ([[0., 0., 0.]], -1, 216), ([0., 0., 0.], 0, 216),
    ([0., 0., 0.], -1, 0), ([0., 0., 0.], -1, 1.5),
])
def test_invalid_entropy_inputs_are_rejected(log_p, min_m, particles):
    with pytest.raises(ValueError):
        load_matrix_helpers()["entropy_from_log_probabilities"](log_p, min_m, particles)


def test_measured_entropy_rejects_provisional_component_offsets():
    # Both phases have locally measured slopes, but no measured phase ratio.
    counts = np.array([[80., 20., 0., 0., 0.], [20., 80., 0., 0., 0.],
                       [0., 0., 100., 0., 0.], [0., 0., 0., 80., 20.],
                       [0., 0., 0., 20., 80.]])
    with pytest.raises(RuntimeError, match="connected full range"):
        load_matrix_helpers()["measured_entropy"](counts, -2, 216)


def test_fixed_bias_histogram_reweighting_uses_lattice_identity_at_gateway():
    entropy = load_matrix_helpers()["entropy_from_histogram"]
    histogram = np.array([[10, 30, 0], [0, 10, 20]])
    bias = np.log([2., 3., 4.])
    expected = np.log((10 * 3 + 20 * 4) / (10 * 2 + 30 * 3)) / 216
    assert entropy(histogram, bias, 216) == pytest.approx(expected)
    assert entropy(histogram, bias + 1000, 216) == pytest.approx(expected)
    assert np.isnan(entropy(np.array([[1, 0, 0], [0, 0, 0]]), bias, 216))


def test_importing_legacy_script_does_not_create_engine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with patch("hpmc.LSMCEngine", side_effect=AssertionError("Import started a simulation")):
        module = importlib.import_module("scripts.transition_matrix")
        assert module.run_tmmc is tmmc.run_tmmc
        assert module.calculate_high_precision_bias is tmmc.calculate_high_precision_bias
    assert not list(tmp_path.iterdir())


def test_config_roundtrip_and_cli_override(tmp_path):
    config = short_config(production_sweeps=5999, max_batches=1)
    source = tmp_path / "input.json"
    source.write_text(json.dumps(asdict(config)))
    assert TMMCConfig.from_json(source) == config
    # Exercise both executable entry points without performing a production run.
    for script in (SCRIPT, ROOT / "scripts" / "run_tmmc.py"):
        base = tmp_path / script.stem
        completed = subprocess.run(
            [sys.executable, str(script), "--config", str(source), "--outdir", str(base),
             "--seed", "23", "--production-sweeps", "0"],
            env=dict(os.environ, MPLBACKEND="Agg"), capture_output=True, text=True, timeout=60,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        saved = json.loads((base / "seed_23" / "config.json").read_text())
        assert saved["production"]["sweeps"] == 0
        assert not (base / "seed_23" / "fcc_hcp_free_energy_results.npz").exists()


@pytest.mark.parametrize("section, key, value", [
    ("training", "min_m", 0), ("training", "batches", 0),
    ("production", "sweeps", -1), ("production", "bias_update_interval", 0),
    ("output", "plot_interval", 0), ("output", "min_e", 200),
])
def test_invalid_config_rejected_before_creating_outputs(tmp_path, section, key, value):
    config = short_config()
    setattr(getattr(config, section), key, value)
    with pytest.raises(ValueError):
        tmmc.run_tmmc(1, tmp_path, config)
    assert not list(tmp_path.iterdir())


def test_retained_eigenvector_solvers():
    counts = np.array([[80., 20., 0.], [20., 150., 30.], [0., 30., 270.]])
    _, probabilities, _, _ = tmmc.calculate_eigenvector_bias(counts)
    np.testing.assert_allclose(probabilities, [1/6, 2/6, 3/6])
    high_precision = tmmc.calculate_high_precision_bias(counts)
    np.testing.assert_allclose(high_precision["probabilities"], probabilities)


def test_legacy_plot_interval_does_not_save_plots_or_add_checkpoints(tmp_path):
    config = short_config(production_sweeps=5999, adaptive=True)
    config.output.plot_interval = 3000
    with contextlib.redirect_stdout(io.StringIO()):
        outdir = tmmc.run_tmmc(7, tmp_path, config)
    with np.load(outdir / "fcc_hcp_free_energy_results.npz") as result:
        np.testing.assert_array_equal(result["sampled_sweeps"], [2000, 4000, 5999])
        np.testing.assert_array_equal(result["bias_update_sweeps"], [2000, 4000])
    assert not list(outdir.glob("convergence_sweep_*.png"))
    assert (outdir / "fcc_hcp_free_energy.png").exists()


def test_legacy_default_output_layout(tmp_path, monkeypatch):
    source = tmp_path / "config.json"
    source.write_text(json.dumps(asdict(short_config(production_sweeps=0, max_batches=1))))
    monkeypatch.chdir(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        outdir = tmmc.main(["--config", str(source), "--seed", "7"])
    assert outdir == Path("tmmc_seed_7")
    assert (outdir / "config.json").exists()
