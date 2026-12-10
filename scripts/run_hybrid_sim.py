import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs

import hpmc
from hpmc.hpmc_ext import LSMCEngine
from hpmc.hybrid_sim import HybridSim, HybridSimConfig
from hpmc.sim import LSMCConfig, SimConfig, SimProgress
from hpmc.sim_utils import OutputConfig, save_sample_plot, save_summary_plots
from hpmc.sphere_sim import LatticeConfig, SystemConfig, build_sphere_state
from hpmc.utils.plot import save_1d_plot, save_2d_matrix_plot


@dataclass
class Config:
    system: SystemConfig
    lattice_1: LatticeConfig
    lattice_2: LatticeConfig
    simulation: SimConfig
    engine: LSMCConfig
    hybrid: HybridSimConfig
    output: OutputConfig

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        raw_engine = raw["lsmc"]
        cfg = cls(
            system=SystemConfig(**raw["system"]),
            lattice_1=LatticeConfig(**raw["lattice_1"]),
            lattice_2=LatticeConfig(**raw["lattice_2"]),
            simulation=SimConfig(
                sweeps_per_batch=raw_engine.get("sweeps_per_batch"),
                max_training_batches=raw_engine.get("max_training_batches"),
                production_batches=raw_engine.get("production_batches"),
            ),
            engine=LSMCConfig(
                min_m=raw_engine.get("min_m"),
                max_m=raw_engine.get("max_m"),
                max_disp=raw_engine.get("max_disp"),
            ),
            hybrid=HybridSimConfig(
                initial_ln_f=raw_engine.get("initial_ln_f", 1.0),
                target_ln_f=raw_engine.get("target_ln_f", 1.0e-7),
                flatness_tolerance=raw_engine.get("flatness_tolerance", 0.2),
                stage_reduction_factor=raw_engine.get("stage_reduction_factor", 0.5),
            ),
            output=OutputConfig(**raw["output"]),
        )
        return cfg

    def save(self, path: str | Path) -> None:
        raw = {
            "system": asdict(self.system),
            "lattice_1": asdict(self.lattice_1),
            "lattice_2": asdict(self.lattice_2),
            "lsmc": {
                **asdict(self.engine),
                **asdict(self.hybrid),
                **asdict(self.simulation),
            },
            "output": asdict(self.output),
        }
        Path(path).write_text(json.dumps(raw, indent=2))


def print_summary(
    hybrid: HybridSim,
    sim_config: SimConfig,
    outdir: str,
    elapsed_time: float,
    console: Console,
) -> None:
    total_sweeps = hybrid.batches_executed * sim_config.sweeps_per_batch
    sweeps_per_second = total_sweeps / max(elapsed_time, 1e-6)
    batches_per_second = hybrid.batches_executed / max(elapsed_time, 1e-6)

    table = Table(
        title="\nSummary",
        title_style="bold magenta",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Parameter / Metric", style="bold white", width=35)
    table.add_column("Value", justify="right", style="green")

    sections = [
        [
            ("Total Batches Run", f"{hybrid.batches_executed:,}"),
            ("Sweeps Per Batch", f"{sim_config.sweeps_per_batch:,}"),
            ("Total Engine Sweeps", f"{total_sweeps:,}"),
        ],
        [
            ("Final Delta F Estimate", f"{hybrid.delta_F:.5f} Kb*T"),
        ],
        [
            ("Total Execution Time", f"{elapsed_time:.2f} seconds"),
            (
                "Engine Batches Velocity",
                f"[bold cyan]{batches_per_second:.2f} b/s[/]",
            ),
            (
                "Engine Sweeps Velocity",
                f"[bold yellow]{sweeps_per_second:,.0f} sweeps/sec[/]",
            ),
            ("Output Run Directory", outdir),
        ],
    ]

    for section in sections:
        table.add_section()
        for label, value in section:
            table.add_row(label, value)
    console.print(table)


def run_wl(
    progress: SimProgress,
    engine: LSMCEngine,
    hybrid: HybridSim,
    config: Config,
    outdir: str,
) -> None:
    sim_config = config.simulation

    progress.reset_total(sim_config.max_training_batches, "Training")

    for batch in range(1, sim_config.max_training_batches + 1):
        engine.run_batch(
            sweeps=sim_config.sweeps_per_batch,
            max_disp=config.engine.max_disp,
        )
        hybrid.normalize_bias_weights()
        progress.advance(status=hybrid.status())

        # If histogram is flat the bias is initialised
        if hybrid.is_visit_counts_flat():
            break

    hybrid.fix_bias()
    progress.console.log(
        "[bold green][INITIALIZED][/] Bias initialised using WL at [bold white]"
        f"{progress.batches_completed * sim_config.sweeps_per_batch} sweeps."
    )


def run_tmmc(
    progress: SimProgress,
    engine: LSMCEngine,
    hybrid: HybridSim,
    config: Config,
    outdir: str,
) -> None:
    sim_config = config.simulation

    progress.reset_total(sim_config.production_batches, "Production")

    for batch in range(1, sim_config.production_batches + 1):
        engine.run_batch(
            sweeps=sim_config.sweeps_per_batch,
            max_disp=config.engine.max_disp,
        )
        hybrid.record_batch(config.engine.m_off, config.system.n_particles)
        progress.advance(status=hybrid.status())

        if batch > config.output.plot_from and batch % config.output.sample_int == 0:
            filename = save_sample_plot(
                hybrid.delta_F_hist, sim_config, config.output, outdir, batch
            )
            progress.console.log(
                f"[bold red][SAVED][/] Saved energy estimate graph to {filename}"
            )

    hybrid.fix_bias()
    progress.console.log(
        "[bold green][INITIALIZED][/] Bias initialised using WL at [bold white]"
        f"{progress.batches_completed * sim_config.sweeps_per_batch} sweeps."
    )


def run_sim(
    seed: int,
    base_dir: str,
    config: Config,
) -> None:
    fcc = build_sphere_state(config.system, config.lattice_1)
    hcp = build_sphere_state(config.system, config.lattice_2)
    assert fcc.n() == hcp.n()

    sim_config = config.simulation
    engine = hpmc.LSMCEngine(
        fcc, hcp, config.engine.min_m, config.engine.max_m, seed=seed
    )
    hybrid = HybridSim(engine, sim_config, config.hybrid)

    outdir = os.path.join(base_dir, f"seed_{seed}")
    os.makedirs(outdir, exist_ok=True)
    config.save(f"{outdir}/config.json")

    progress = SimProgress(
        total_batches=0,
        print_interval=config.output.print_int,
    )

    interrupted = False
    try:
        with progress:
            run_wl(progress, engine, hybrid, config, outdir)
            run_tmmc(progress, engine, hybrid, config, outdir)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        hybrid.save_result(outdir)
        save_summary_plots(hybrid.lsmc, outdir)
        print_summary(
            hybrid,
            sim_config,
            outdir,
            progress.elapsed_time,
            progress.console,
        )

    if interrupted:
        progress.console.print(
            f"\n[Interrupted] Saved checkpoint at batch {hybrid.batches_executed}."
        )
    else:
        progress.console.print("\n[bold green]All batches completed successfully![/]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", "-s", type=int, default=1, help="RNG seed for this replica"
    )
    parser.add_argument(
        "--outdir",
        "-d",
        type=str,
        required=True,
        help="Output directory (outputs in outdir/seed_[seed]/)",
    )
    parser.add_argument(
        "--config", "-c", type=str, required=True, help="Config filename"
    )

    args = parser.parse_args()

    # Make output directory
    dirname = f"{args.outdir}/"
    os.makedirs(dirname, exist_ok=True)

    # Parse config from json
    config = Config.from_json(args.config)

    run_sim(args.seed, dirname, config)
