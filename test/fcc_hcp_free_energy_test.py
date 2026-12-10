import argparse
import numpy as np
import matplotlib.pyplot as plt

import hpmc
from hpmc.utils.lattice import generate_lattice


def calculate_updated_bias(collection, min_pair_count=5):
    """Fit b[j] - b[i] = log(T[i,j]) - log(T[j,i]), as in training."""
    row_totals = collection.sum(axis=1)
    reciprocal = (collection >= min_pair_count) & (collection.T >= min_pair_count)
    i, j = np.where(np.triu(reciprocal, k=1))
    if len(i) == 0:
        raise RuntimeError("No sufficiently sampled reciprocal transitions")

    # One equation per reciprocal pair; fix b[0] = 0 to remove the arbitrary offset.
    equations = np.arange(len(i))
    A = np.zeros((len(i), len(collection)))
    A[equations, i] = -1.0
    A[equations, j] = 1.0
    differences = (
        np.log(collection[i, j]) - np.log(row_totals[i])
        - np.log(collection[j, i]) + np.log(row_totals[j])
    )
    weights = np.sqrt(1.0 / (1.0 / collection[i, j] + 1.0 / collection[j, i]))
    weights /= weights.max()
    fitted, _, rank, _ = np.linalg.lstsq(
        A[:, 1:] * weights[:, None], differences * weights, rcond=None,
    )
    if rank != len(collection) - 1:
        raise RuntimeError("Reciprocal transitions do not connect the full range")
    bias = np.concatenate(([0.0], fitted))
    return bias - bias.max()


def main(bias_file="converged_bias.npz", results_file="fcc_hcp_6x6x6_results.npz", collection_file=None):
    """Continue collecting transitions and refining a locally saved bias."""
    # Load the initial bias and the system it was trained for.
    with np.load(bias_file) as saved:
        bias = np.array(saved["bias_weights"], dtype=np.float64, copy=True)
        min_M = int(saved["min_M"])
        max_M = int(saved["max_M"])
        radius = float(saved["radius"])
        packing_fraction = float(saved["packing_fraction"])
        nx = int(saved["nx"])
        ny = int(saved["ny"])
        nz = int(saved["nz"])

        if not bool(saved["convergence_checks_passed"]):
            raise ValueError("Saved bias did not pass its stopping checks")

        if (
            str(saved["lattice_a"]) != "fcc"
            or str(saved["lattice_b"]) != "hcp"
        ):
            raise ValueError("This test requires FCC as A and HCP as B")

    if (nx, ny, nz) != (6, 6, 6):
        raise ValueError("This first test requires 6x6x6 lattices")

    n_bins = max_M - min_M + 1

    if bias.shape != (n_bins,) or not np.all(np.isfinite(bias)):
        raise ValueError("Invalid saved bias array")

    # New checkpoints include counts; older ones can use matching diagnostics.
    with np.load(bias_file if collection_file is None else collection_file) as saved:
        if "collection" not in saved:
            raise ValueError("No saved collection counts; supply --collection-file with matching training diagnostics")
        initial_collection = np.array(saved["collection"], dtype=np.float64, copy=True)
        if (initial_collection.shape != (n_bins, n_bins)
                or not np.all(np.isfinite(initial_collection))
                or np.any(initial_collection < 0) or not np.isfinite(initial_collection.sum())):
            raise ValueError("Invalid saved collection matrix")
        if "macrostates" in saved and not np.array_equal(saved["macrostates"], np.arange(min_M, max_M + 1)):
            raise ValueError("Saved collection macrostate range does not match the bias")
        for key, expected in (("min_M", min_M), ("max_M", max_M)):
            if key in saved and int(saved[key]) != expected:
                raise ValueError("Saved collection macrostate range does not match the bias")

    def read_collection():
        # Keep training counts once, plus all new counts accumulated by the engine.
        macrostates = range(min_M, max_M + 1)
        return initial_collection + np.array([
            [engine.collection_count(i, j) for j in macrostates]
            for i in macrostates
        ], dtype=np.float64)

    def make_state(lattice_type):
        x, y, z, box = generate_lattice(
            packing_fraction, radius, lattice_type, nx, ny, nz
        )

        cfg = hpmc.SphereConfig(radius=radius)
        lat = hpmc.Lattice.from_box_lengths(box[0], box[1], box[2])
        state = hpmc.State(cfg, lat)
        state.set_coords(x, y, z)

        if state.count_all_overlaps() != 0:
            raise RuntimeError("Initial configuration contains overlaps")

        return state


    fcc = make_state("fcc")
    hcp = make_state("hcp")
    n_particles = fcc.n()

    production_seed = 12345
    engine = hpmc.LSMCEngine(
        fcc, hcp, min_M, max_M, seed=production_seed
    )

    engine.set_bias_weights(bias)
    engine.wl_ln_f = 0.0

    max_disp = 0.1

    # Initial settling budget; increase and compare runs to assess equilibration.
    equilibration_sweeps = 10_000
    engine.run_batch(
        sweeps=equilibration_sweeps,
        max_disp=max_disp,
    )

    # Keep separate histograms for the active lattice.
    # This correctly assigns gateway samples at M = 0.
    histogram = np.zeros((2, n_bins), dtype=np.int64)
    # Entropy reweighting must use samples collected under the same bias.
    entropy_histogram = np.zeros_like(histogram)
    entropy_start_sweep = 0

    def log_partition_estimate(counts):
        occupied = counts > 0

        if not np.any(occupied):
            raise RuntimeError(
                "Both lattice identities must be sampled before estimating ΔS"
            )

        # Remove the sampling factor exp(-bias).
        terms = np.log(counts[occupied]) + bias[occupied]
        maximum = terms.max()

        return maximum + np.log(np.exp(terms - maximum).sum())


    production_sweeps = 100_000_000
    sample_interval = 1000
    bias_update_interval = 10_000
    phase_changes = 0
    previous_phase = None
    sampled_sweeps = []
    delta_s_history = []

    for sweep in range(1, production_sweeps + 1):
        engine.run_batch(sweeps=1, max_disp=max_disp)

        phase = 0 if engine.active_lattice == hpmc.LatticeType.A else 1
        index = engine.M - min_M
        histogram[phase, index] += 1
        entropy_histogram[phase, index] += 1

        if previous_phase is not None and phase != previous_phase:
            phase_changes += 1
        previous_phase = phase

        if sweep % sample_interval == 0 or sweep == production_sweeps:
            sampled_sweeps.append(sweep)
            if np.all(entropy_histogram.sum(axis=1) > 0):
                estimate = (
                    log_partition_estimate(entropy_histogram[1])
                    - log_partition_estimate(entropy_histogram[0])
                ) / n_particles
            else:
                # No estimate is possible until both lattice identities are seen.
                estimate = np.nan
            delta_s_history.append(estimate)

        if sweep % bias_update_interval == 0 and sweep < production_sweeps:
            collection = read_collection()
            assert collection.sum() == initial_collection.sum() + (equilibration_sweeps + sweep) * n_particles
            try:
                new_bias = calculate_updated_bias(collection)
            except (RuntimeError, np.linalg.LinAlgError) as error:
                print(f"Bias unchanged: {error}")
            else:
                engine.set_bias_weights(new_bias)
                bias = new_bias
                # Only the entropy interval resets; the collection matrix is retained.
                entropy_histogram.fill(0)
                entropy_start_sweep = sweep
                print(f"Updated bias at sweep {sweep}; collection counts retained")

        if sweep % 10_000 == 0:
            print(
                f"Sweep {sweep}/{production_sweeps}: "
                f"FCC samples={histogram[0].sum()}, "
                f"HCP samples={histogram[1].sum()}, "
                f"observed phase changes={phase_changes}"
            )

    assert histogram.sum() == production_sweeps
    assert engine.wl_ln_f == 0.0
    np.testing.assert_array_equal(engine.bias_weights, bias)

    collection = read_collection()
    assert collection.sum() == initial_collection.sum() + (equilibration_sweeps + production_sweeps) * n_particles
    if np.all(entropy_histogram.sum(axis=1) > 0):
        log_Z_fcc = log_partition_estimate(entropy_histogram[0])
        log_Z_hcp = log_partition_estimate(entropy_histogram[1])
    else:
        log_Z_fcc = log_Z_hcp = np.nan
        print("Entropy unavailable: both lattices must be sampled within the final fixed-bias interval")

    # For hard spheres at equal N, V and T, ΔU = 0 and ΔS/k_B = -ΔF/(k_B T).
    # Report ΔS = S_HCP - S_FCC, including its per-particle value.
    delta_S_over_kB = log_Z_hcp - log_Z_fcc
    delta_s_over_kB = delta_S_over_kB / n_particles

    print(f"N = {n_particles}")
    print(f"ΔS_HCP−FCC / k_B = {delta_S_over_kB:.8g}")
    print(f"ΔS_HCP−FCC / (N k_B) = {delta_s_over_kB:.8g}")

    np.savez_compressed(
        results_file,
        histogram=histogram,
        entropy_histogram=entropy_histogram,
        entropy_start_sweep=entropy_start_sweep,
        collection=collection,
        bias_update_interval=bias_update_interval,
        bias_weights=bias,
        min_M=min_M,
        max_M=max_M,
        packing_fraction=packing_fraction,
        radius=radius,
        n_particles=n_particles,
        seed=production_seed,
        equilibration_sweeps=equilibration_sweeps,
        production_sweeps=production_sweeps,
        observed_phase_changes=phase_changes,
        delta_S_over_kB=delta_S_over_kB,
        delta_s_over_kB=delta_s_over_kB,
        sampled_sweeps=np.asarray(sampled_sweeps),
        delta_s_history=np.asarray(delta_s_history),
        bias_file=bias_file,
    )

    # Each estimate uses only samples since the last bias update; no error bars.
    # Stored values are HCP minus FCC; reverse the sign for the paper's convention.
    paper_entropy_history = -1e5 * np.asarray(delta_s_history)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sampled_sweeps, paper_entropy_history, label="Current fixed-bias interval")
    ax.axhline(133, color="black", linestyle="--", label="Published reference: 133 ± 3")
    ax.axhspan(130, 136, color="grey", alpha=0.2)
    ax.set_xlabel("Production sweeps (after equilibration)")
    ax.set_ylabel(r"$10^5(S_{\mathrm{FCC}}-S_{\mathrm{HCP}})/(N k_B)$")
    ax.set_ylim(0,300)
    ax.set_title("Running FCC–HCP entropy difference")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refine a saved bias while retaining collection counts.")
    parser.add_argument("--bias-file", default="converged_bias.npz")
    parser.add_argument("--results-file", default="fcc_hcp_6x6x6_results.npz")
    parser.add_argument("--collection-file", default=None, help="Matching diagnostics for an older bias file without counts")
    args = parser.parse_args()
    main(bias_file=args.bias_file, results_file=args.results_file, collection_file=args.collection_file)
