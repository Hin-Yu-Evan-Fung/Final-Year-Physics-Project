"""Average cumulative TMMC entropy histories across independent replicas."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


MATCH_FIELDS = (
    "n_particles", "radius", "packing_fraction", "nx", "ny", "nz", "min_M", "max_M",
    "lattice_a", "lattice_b", "requested_bias_method", "adapt_production_bias",
    "bias_update_interval", "equilibration_sweeps", "production_sweeps", "entropy_estimator",
)


def average_runs(files):
    """Return an equally weighted mean, sample SD and SEM at matching checkpoints.

    Each seed supplies one observation at a checkpoint. Successive checkpoints
    are correlated; the SEM is a pointwise uncertainty, not a simultaneous band.
    """
    files = [Path(path) for path in files]
    if len(files) < 2:
        raise ValueError("At least two independent runs are needed to estimate an error")
    histories, seeds, training_sweeps, configs = [], [], [], []
    reference = None
    for path in files:
        with np.load(path, allow_pickle=False) as saved:
            metadata = {key: saved[key].item() for key in MATCH_FIELDS}
            if metadata["entropy_estimator"] != "cumulative collection matrix":
                raise ValueError(f"{path}: expected the cumulative collection-matrix estimator")
            seed = int(saved["seed"])
            if seed in seeds:
                raise ValueError(f"Duplicate seed {seed}; replicas must use distinct seeds")
            sweeps = np.array(saved["sampled_sweeps"], copy=True)
            entropy = np.array(saved["delta_s_history"], dtype=float, copy=True)
            if (sweeps.ndim != 1 or not len(sweeps) or sweeps.dtype.kind not in "iu"
                    or np.any(sweeps <= 0) or np.any(np.diff(sweeps) <= 0)):
                raise ValueError(f"{path}: sweep checkpoints must be positive increasing integers")
            if entropy.shape != sweeps.shape or not np.all(np.isfinite(entropy)):
                raise ValueError(f"{path}: entropy history must match the sweep grid and be finite")
            if sweeps[-1] != metadata["production_sweeps"]:
                raise ValueError(f"{path}: incomplete production history")
            if reference is None:
                reference, common_sweeps = metadata, sweeps
            else:
                differences = [key for key in MATCH_FIELDS if metadata[key] != reference[key]]
                if differences:
                    raise ValueError(f"{path}: incompatible run settings: {', '.join(differences)}")
                if not np.array_equal(sweeps, common_sweeps):
                    raise ValueError(f"{path}: sweep checkpoints differ; use identical recording intervals")
            histories.append(entropy)
            seeds.append(seed)
            training_sweeps.append(int(saved["training_sweeps"]))
        config_path = path.parent / "config.json"
        if config_path.exists():
            raw = json.loads(config_path.read_text())
            configs.append({key: raw[key] for key in ("system", "training", "production")})
        else:
            configs.append(None)
    # Older outputs lack config.json; compare all available metadata in that case.
    known_configs = [config for config in configs if config is not None]
    if any(config != known_configs[0] for config in known_configs[1:]):
        raise ValueError("Resolved system, training or production configs differ between runs")
    values = np.stack(histories)
    sd = values.std(axis=0, ddof=1)
    return {
        "sampled_sweeps": common_sweeps,
        "seeds": np.asarray(seeds),
        "training_sweeps": np.asarray(training_sweeps),
        "per_seed_delta_s_history": values,
        "mean_delta_s_history": values.mean(axis=0),
        "std_delta_s_history": sd,
        "sem_delta_s_history": sd / np.sqrt(len(seeds)),
        "n_runs": len(seeds),
        "metadata": reference,
        "input_files": [str(path.resolve()) for path in files],
        "config_metadata_complete": len(known_configs) == len(files),
    }


def save_average(result, outdir, *, error="sem", ylim=None, benchmark=133.0, benchmark_error=3.0):
    """Save a mean-only graph, lossless NPZ, CSV table and final JSON summary."""
    if error not in ("sem", "std"):
        raise ValueError("error must be 'sem' or 'std'")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    n = result["n_runs"]
    mean = -1e5 * result["mean_delta_s_history"]
    sd = 1e5 * result["std_delta_s_history"]
    sem = 1e5 * result["sem_delta_s_history"]
    spread = sem if error == "sem" else sd
    label = "standard error of the mean" if error == "sem" else "sample standard deviation across runs"
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    x = result["sampled_sweeps"] / 1e6
    ax.plot(x, mean, label=f"Mean cumulative collection-matrix estimate ({n} runs)")
    ax.fill_between(x, mean - spread, mean + spread, alpha=0.25, label=f"±1 {label}")
    if benchmark is not None:
        ax.axhline(benchmark, color="black", linestyle="--", linewidth=1,
                   label=f"Reference: {benchmark:g} ± {benchmark_error:g}")
        ax.axhspan(benchmark - benchmark_error, benchmark + benchmark_error, color="grey", alpha=0.12)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Production sweeps per run (millions, after equilibration)")
    ax.set_ylabel(r"$10^5(S_{\mathrm{FCC}}-S_{\mathrm{HCP}})/(N k_B)$")
    ax.set_title("FCC–HCP entropy: mean across independent seeds")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(outdir / "entropy_mean.png", dpi=200)
    fig.savefig(outdir / "entropy_mean.pdf")
    np.savez_compressed(
        outdir / "entropy_mean.npz",
        **{key: value for key, value in result.items() if key not in ("metadata", "input_files")},
        input_files=np.asarray(result["input_files"]), metadata_json=json.dumps(result["metadata"]),
        plot_error=error,
    )
    table = np.column_stack((result["sampled_sweeps"], result["mean_delta_s_history"],
                             result["std_delta_s_history"], result["sem_delta_s_history"], mean, sd, sem))
    np.savetxt(outdir / "entropy_mean.csv", table, delimiter=",", comments="",
               header="production_sweeps,mean_HCP_minus_FCC_per_NkB,sd_HCP_minus_FCC_per_NkB,sem_HCP_minus_FCC_per_NkB,mean_FCC_minus_HCP_times_1e5,sd_times_1e5,sem_times_1e5",
               fmt=["%d"] + ["%.17g"] * 6)
    summary = {
        "n_runs": n, "seeds": result["seeds"].tolist(),
        "production_sweeps_per_run": int(result["sampled_sweeps"][-1]),
        "training_sweeps_per_run": result["training_sweeps"].tolist(),
        "estimator": "mean of independent cumulative collection-matrix entropy estimates",
        "units": "1e5 * (S_FCC - S_HCP) / (N k_B)",
        "final_mean": float(mean[-1]), "final_sample_sd": float(sd[-1]),
        "final_sem": float(sem[-1]), "plotted_error": error,
        "config_metadata_complete": result["config_metadata_complete"],
        "metadata": result["metadata"], "input_files": result["input_files"],
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
