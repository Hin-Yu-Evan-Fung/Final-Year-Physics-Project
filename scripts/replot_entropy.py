"""Replot the cumulative collection-matrix entropy estimate against sweeps."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from hpmc.tmmc import OutputConfig, TMMCConfig, save_entropy_plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int, help="Seed in the old tmmc_seed_<seed> layout")
    source.add_argument("--results", type=Path, help="Path to a saved results NPZ")
    parser.add_argument("--ylim", type=float, nargs=2, default=(40.0, 160.0),
                        metavar=("LOW", "HIGH"), help="Vertical limits for the detailed view.")
    parser.add_argument("--output", type=Path, help="Optional destination PNG")
    args = parser.parse_args()
    if not np.all(np.isfinite(args.ylim)) or args.ylim[0] >= args.ylim[1]:
        parser.error("--ylim requires finite limits with LOW < HIGH")

    root = Path(__file__).resolve().parents[1]
    source = args.results if args.results else root / f"tmmc_seed_{args.seed}" / "fcc_hcp_free_energy_results.npz"
    destination = args.output or source.parent / "fcc_hcp_free_energy_replot.png"
    config_file = source.parent / "config.json"
    output = TMMCConfig.from_json(config_file).output if config_file.exists() else OutputConfig()
    output.min_e, output.max_e = args.ylim
    with np.load(source) as saved:
        save_entropy_plot(
            saved["sampled_sweeps"], saved["delta_s_history"],
            destination, output,
        )
    print(destination)


if __name__ == "__main__":
    main()
