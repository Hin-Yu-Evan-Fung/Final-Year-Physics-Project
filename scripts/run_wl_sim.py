import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

import hpmc
from hpmc.hpmc_ext import LSMCEngine
from hpmc.sim import LSMCConfig, SimConfig, SimProgress
from hpmc.sphere_sim import LatticeConfig, SystemConfig, build_sphere_state
from hpmc.utils.plot import save_1d_plot
from hpmc.wl_sim import WLSim, WLSimConfig


@dataclass
class OutputConfig:
    print_int: int = 10
    sample_int: int = 500
    plot_from: int = 2000
    e_scale: float = 1e5
    min_e: float = -500.0
    max_e: float = 500.0
    benchmark_e: float | None = 133.0


@dataclass
class Config:
    system: SystemConfig
    lattice_1: LatticeConfig
    lattice_2: LatticeConfig
    simulation: SimConfig
    engine: LSMCConfig
    wl: WLSimConfig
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
            wl=WLSimConfig(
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
                **asdict(self.wl),
                **asdict(self.simulation),
            },
            "output": asdict(self.output),
        }
        Path(path).write_text(json.dumps(raw, indent=2))


def save_summary_plots(wl: WLSim, outdir: str) -> None:
    min_m = wl.lsmc.min_M
    max_m = wl.lsmc.max_M
    m_axis = np.arange(min_m, max_m + 1, dtype=np.int32)

    save_1d_plot(
        m_axis,
        wl.lsmc.bias_weights,
        f"{outdir}/final_bias.png",
        "Sampling bias",
        "Overlap parameter M",
        "Bias",
        xlim=(min_m, max_m),
    )
    save_1d_plot(
        m_axis,
        np.exp(wl.lsmc.bias_weights),
        f"{outdir}/final_bias_exp.png",
        "Exponentiated sampling bias",
        "Overlap parameter M",
        "Exp(Bias)",
        xlim=(min_m, max_m),
    )


def save_sample_plot(
    wl: WLSim,
    sim_config: SimConfig,
    output_config: OutputConfig,
    outdir: str,
    batch: int,
) -> str:
    sweeps = sim_config.sweeps_per_batch
    filename = f"{outdir}/convergence_batch_{batch}.png"
    benchmark = output_config.benchmark_e
    hline = (
        (benchmark, f"Literature Benchmark ({benchmark})")
        if benchmark is not None
        else None
    )

    save_1d_plot(
        np.arange(output_config.plot_from * sweeps, batch * sweeps, sweeps),
        np.array(wl.delta_F_hist[output_config.plot_from :]) * output_config.e_scale,
        filename,
        f"Free Energy Convergence (Batch: {batch})",
        "No. of Monte Carlo Sweeps",
        "Free energy estimate ($10^5k_BT$)",
        ylim=(output_config.min_e, output_config.max_e),
        hline=hline,
    )
    return filename


def print_summary(
    wl: WLSim,
    sim_config: SimConfig,
    outdir: str,
    elapsed_time: float,
    console: Console,
) -> None:
    total_sweeps = wl.batches_executed * sim_config.sweeps_per_batch
    sweeps_per_second = total_sweeps / max(elapsed_time, 1e-6)
    batches_per_second = wl.batches_executed / max(elapsed_time, 1e-6)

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
            ("Total Batches Run", f"{wl.batches_executed:,}"),
            ("Sweeps Per Batch", f"{sim_config.sweeps_per_batch:,}"),
            ("Total Engine Sweeps", f"{total_sweeps:,}"),
        ],
        [
            ("Final Convergence ln(f)", f"{wl.lsmc.wl_ln_f:.10f}"),
            ("Final Delta F Estimate", f"{wl.delta_F:.5f} Kb*T"),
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


def training(
    progress: SimProgress, engine: LSMCEngine, wl: WLSim, config: Config, outdir: str
) -> None:
    sim_config = config.simulation

    progress.reset_total(sim_config.max_training_batches, "Training")

    for batch in range(1, sim_config.max_training_batches + 1):
        engine.run_batch(
            sweeps=sim_config.sweeps_per_batch,
            max_disp=config.engine.max_disp,
        )
        wl.normalize_bias_weights()
        wl.record_batch(config.engine.m_off, config.system.n_particles)

        progress.advance(status=wl.status())

        # If histogram is flat update wl_ln_f
        if not wl.is_visit_counts_flat():
            continue

        wl.update_wl_ln_f()
        progress.console.log(
            "[bold yellow][UPDATED][/] ln(f) dropped to [bold white]"
            f"{wl.lsmc.wl_ln_f:.10f}[/] at "
            f"{batch * sim_config.sweeps_per_batch} sweeps."
        )

        # If target is reached, reset wl_ln_f to 0.0 and move onto production run
        if engine.wl_ln_f > config.wl.target_ln_f:
            continue

        wl.fix_bias()
        progress.console.log(
            "[bold green][CONVERGED][/] Converged at [bold white]"
            f"{batch * sim_config.sweeps_per_batch} sweeps."
        )
        break
    else:
        wl.fix_bias()
        progress.console.log(
            "[bold green][CONVERGED][/] Max training run reached at [bold white]"
            f"{sim_config.max_training_batches} sweeps."
        )


def production(
    progress: SimProgress, engine: LSMCEngine, wl: WLSim, config: Config, outdir: str
) -> None:
    sim_config = config.simulation

    progress.reset_total(sim_config.production_batches, "Production")

    for batch in range(1, sim_config.production_batches + 1):
        engine.run_batch(
            sweeps=sim_config.sweeps_per_batch,
            max_disp=config.engine.max_disp,
        )
        wl.normalize_bias_weights()
        wl.record_production_batch(config.engine.m_off, config.system.n_particles)

        progress.advance(status=wl.status())

        if batch > config.output.plot_from and batch % config.output.sample_int == 0:
            filename = save_sample_plot(wl, sim_config, config.output, outdir, batch)
            progress.console.log(
                f"[bold red][SAVED][/] Saved energy estimate graph to {filename}"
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
    wl = WLSim(engine, sim_config, config.wl)

    outdir = os.path.join(base_dir, f"seed_{seed}")
    os.makedirs(outdir, exist_ok=True)
    progress = SimProgress(
        total_batches=0,
        print_interval=config.output.print_int,
    )

    interrupted = False
    try:
        with progress:
            training(progress, engine, wl, config, outdir)
            production(progress, engine, wl, config, outdir)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        wl.save_result(outdir)
        save_summary_plots(wl, outdir)
        print_summary(
            wl,
            sim_config,
            outdir,
            progress.elapsed_time,
            progress.console,
        )

    if interrupted:
        progress.console.print(
            f"\n[Interrupted] Saved checkpoint at batch {wl.batches_executed}."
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
