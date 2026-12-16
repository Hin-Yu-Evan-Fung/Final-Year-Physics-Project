"""Plot the mean cumulative TMMC entropy and its error across independent seeds."""

import argparse
from pathlib import Path

import numpy as np

from hpmc.tmmc_ensemble import average_runs, save_average


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True, help="Base folder containing seed_<seed>/")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)), help="Expected seeds (default: 1 through 10)")
    parser.add_argument("--summary-dir", type=Path, help="Output folder (default: outdir/ensemble)")
    parser.add_argument("--error", choices=("sem", "std"), default="sem")
    parser.add_argument("--ylim", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--benchmark", type=float, default=133.0)
    parser.add_argument("--benchmark-error", type=float, default=3.0)
    args = parser.parse_args()
    if args.ylim and (not np.all(np.isfinite(args.ylim)) or args.ylim[0] >= args.ylim[1]):
        parser.error("--ylim requires finite increasing limits")
    if not np.isfinite(args.benchmark) or not np.isfinite(args.benchmark_error) or args.benchmark_error < 0:
        parser.error("Reference and reference error must be finite, and the error nonnegative")
    files = [args.outdir / f"seed_{seed}" / "fcc_hcp_free_energy_results.npz" for seed in args.seeds]
    try:
        for seed, path in zip(args.seeds, files):
            with np.load(path, allow_pickle=False) as saved:
                if int(saved["seed"]) != seed:
                    raise ValueError(f"{path}: saved seed does not match requested seed {seed}")
        result = average_runs(files)
        destination = args.summary_dir or args.outdir / "ensemble"
        summary = save_average(result, destination, error=args.error, ylim=args.ylim,
                               benchmark=None if args.no_reference else args.benchmark,
                               benchmark_error=args.benchmark_error)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"{summary['n_runs']} runs: final mean = {summary['final_mean']:.6g} ± {summary['final_sem']:.4g} (SEM; plot units)")
    print(f"Sample SD across runs = {summary['final_sample_sd']:.6g}")
    print(f"Saved mean plot, data and summary in {destination}")


if __name__ == "__main__":
    main()
