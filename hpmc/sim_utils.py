from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from hpmc.sim import SimConfig
from hpmc.utils.plot import save_1d_plot


@dataclass
class OutputConfig:
    print_int: int = 10
    sample_int: int = 500
    plot_from: int = 2000
    e_scale: float = 1e5
    min_e: float = -500.0
    max_e: float = 500.0
    benchmark_e: float | None = 133.0


class BiasEngine(Protocol):
    min_M: int
    max_M: int
    bias_weights: np.ndarray


def save_summary_plots(engine: BiasEngine, outdir: str) -> None:
    min_m = engine.min_M
    max_m = engine.max_M
    m_axis = np.arange(min_m, max_m + 1, dtype=np.int32)

    save_1d_plot(
        m_axis,
        engine.bias_weights,
        f"{outdir}/final_bias.png",
        "Sampling bias",
        "Overlap parameter M",
        "Bias",
        xlim=(min_m, max_m),
    )
    save_1d_plot(
        m_axis,
        np.exp(engine.bias_weights),
        f"{outdir}/final_bias_exp.png",
        "Exponentiated sampling bias",
        "Overlap parameter M",
        "Exp(Bias)",
        xlim=(min_m, max_m),
    )


def save_sample_plot(
    delta_f_hist: Sequence[float],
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
        np.asarray(delta_f_hist[output_config.plot_from :]) * output_config.e_scale,
        filename,
        f"Free Energy Convergence (Batch: {batch})",
        "No. of Monte Carlo Sweeps",
        "Free energy estimate ($10^5k_BT$)",
        ylim=(output_config.min_e, output_config.max_e),
        hline=hline,
    )
    return filename
