"""Short end-to-end runs of the existing single-file TMMC script."""

import ast
from decimal import Decimal, localcontext
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "transition_matrix.py"


def run_short_simulation(tmp_path, method="least_squares", production_sweeps=59, max_batches=100):
    # Change runtime/physical constants in a temporary copy only. The relaxed
    # stopping checks exercise stage transitions, not scientific convergence.
    source = SCRIPT.read_text()
    # The user can change the simulation range without breaking these short tests.
    source, replaced = re.subn(r"^min_M, max_M = .+$", "min_M, max_M = -1, 1", source, flags=re.MULTILINE)
    assert replaced == 1
    packing_conversion = np.sqrt(2) * (4 / 3) * np.pi * 0.5**3
    replacements = {
        "reduced_density = 0.7778": f"reduced_density = {0.3 / packing_conversion!r}",
        "sweeps_per_batch = 1000": "sweeps_per_batch = 20",
        "max_batches = 20000": f"max_batches = {max_batches}",
        "convergence_window = 100": "convergence_window = 10",
        "bias_tolerance = 0.05": "bias_tolerance = 20.0",
        "min_recent_attempts = 50": "min_recent_attempts = 1",
        "min_recent_round_trips = 3": "min_recent_round_trips = 1",
    }
    for original, replacement in replacements.items():
        assert source.count(original) == 1
        source = source.replace(original, replacement)
    script = tmp_path / "short_transition_matrix.py"
    script.write_text(source)
    runner = """
import runpy
import sys
import hpmc

original_engine = hpmc.LSMCEngine
created = []
def tracked_engine(*args, **kwargs):
    engine = original_engine(*args, **kwargs)
    created.append(engine)
    return engine
hpmc.LSMCEngine = tracked_engine
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
assert len(created) == 1, 'Training and measurement must share one engine'
"""
    environment = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=str(SCRIPT.parents[1]))
    completed = subprocess.run(
        [sys.executable, "-c", runner, str(script), "--bias-method", method,
         "--seed", "7", "--production-sweeps", str(production_sweeps),
         "--equilibration-sweeps", "2", "--bias-update-interval", "20"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    prefix = "tmmc_eigenvector" if method == "eigenvector" else "tmmc"
    outdir = tmp_path / f"{prefix}_seed_7"
    checkpoint = outdir / "converged_bias.npz" if method == "eigenvector" else tmp_path / "converged_bias.npz"
    return completed, outdir, checkpoint


@pytest.mark.parametrize("method", ["least_squares", "eigenvector"])
def test_same_engine_counts_and_estimator_continue_into_measurement(tmp_path, method):
    _, outdir, checkpoint = run_short_simulation(tmp_path, method)
    with np.load(checkpoint) as training, np.load(outdir / "fcc_hcp_free_energy_results.npz") as result:
        assert np.all(result["collection"] >= training["collection"])
        assert result["collection"].sum() == training["collection"].sum() + 61 * 216
        assert training["collection"].sum() == result["training_sweeps"] * 216
        assert result["histogram"].sum() == 59
        assert "entropy_histogram" not in result
        assert str(result["entropy_estimator"]) == "cumulative collection matrix"
        np.testing.assert_array_equal(result["sampled_sweeps"], [20, 40, 59])
        np.testing.assert_array_equal(result["bias_update_sweeps"], [20, 40])
        expected_method = "stationary eigenvector" if method == "eigenvector" else "weighted least squares"
        assert np.all(result["applied_bias_methods"] == expected_method)
        assert str(result["requested_bias_method"]) == method
        # Reconstruct the final matrix estimate independently of the applied
        # sampling bias, which was last updated at sweep 40 rather than 59.
        helpers = load_matrix_helpers()
        counts = result["collection"]
        if method == "eigenvector":
            inferred = helpers["calculate_high_precision_bias"](counts)["bias"]
        else:
            inferred, _, _ = helpers["calculate_bias"](counts, np.zeros(3), np.ones(3, bool))
        expected_log_p = inferred - np.logaddexp.reduce(inferred)
        np.testing.assert_allclose(result["log_probabilities"], expected_log_p, atol=1e-12)
        probabilities = np.exp(expected_log_p)
        p_fcc = probabilities[0] + 0.5 * probabilities[1]
        p_hcp = probabilities[2] + 0.5 * probabilities[1]
        assert result["delta_s_over_kB"] == pytest.approx(np.log(p_hcp / p_fcc) / 216)
        assert result["delta_s_history"][-1] == result["delta_s_over_kB"]
        assert str(result["probability_method"]) == expected_method
    assert (outdir / "fcc_hcp_free_energy.png").exists()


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
    # Extract only numerical helpers; importing the script would start a run.
    names = {
        "calculate_transition_matrix", "reciprocal_components", "calculate_bias",
        "_stationary_bias_at_precision", "calculate_high_precision_bias",
        "entropy_from_log_probabilities",
    }
    tree = ast.parse(SCRIPT.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"np": np, "Decimal": Decimal, "localcontext": localcontext}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SCRIPT), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("method", ["least_squares", "eigenvector"])
def test_collection_matrix_with_known_equilibrium_phase_ratio(method):
    helpers = load_matrix_helpers()
    # Symmetric flows give p(M) proportional to row totals [100, 200, 300].
    # Thus FCC = 100 + 200/2; HCP = 300 + 200/2; HCP/FCC = 2.
    collection = np.array([[80., 20., 0.], [20., 150., 30.], [0., 30., 270.]])
    if method == "eigenvector":
        log_p = helpers["calculate_high_precision_bias"](collection)["bias"]
    else:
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
