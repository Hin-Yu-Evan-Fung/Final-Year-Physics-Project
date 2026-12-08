import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hpmc import LSMCEngine
from hpmc.sim import SimConfig
from hpmc.utils.math import calculate_free_energy


@dataclass
class WLSimConfig:
    initial_ln_f: float = 1.0
    target_ln_f: float = 1.0e-7
    flatness_tolerance: float = 0.2
    stage_reduction_factor: float = 0.5


class WLSim:
    """Track Wang-Landau state and operations for a simulation run."""

    def __init__(
        self,
        engine: LSMCEngine,
        sim_config: SimConfig,
        config: WLSimConfig | None = None,
    ):
        self.lsmc = engine
        self.sim_config = sim_config
        self.config = config or WLSimConfig()

        self.lsmc.wl_ln_f = self.config.initial_ln_f
        self.delta_F = 0.0
        self.delta_F_hist: list[float] = []
        self.batches_executed = 0
        self.production_batches_executed = 0

    def is_visit_counts_flat(self, tolerance: float | None = None) -> bool:
        """Check that all bins are visited and close to the mean count."""
        tolerance = self.config.flatness_tolerance if tolerance is None else tolerance
        counts = self.lsmc.visit_counts
        min_val = np.min(counts)
        if min_val <= 0:
            return False
        avg_val = np.mean(counts)
        return bool(
            (min_val > (1.0 - tolerance) * avg_val)
            and (np.max(counts) < (1.0 + tolerance) * avg_val)
        )

    def normalize_bias_weights(self) -> None:
        """Shift bias weights by their maximum to prevent numerical overflow."""
        weights = self.lsmc.bias_weights
        self.lsmc.set_bias_weights(weights - np.max(weights))

    def record_batch(self, m_off: int, n_particles: int) -> None:
        self.batches_executed += 1

    def record_production_batch(self, m_off: int, n_particles: int) -> None:
        """Record free-energy data for a completed batch, when enabled."""
        counts = self.lsmc.visit_counts
        if np.min(counts) > 0:
            self.delta_F = calculate_free_energy(
                counts, self.lsmc.bias_weights, m_off, n_particles
            )
        self.delta_F_hist.append(self.delta_F)
        self.batches_executed += 1
        self.production_batches_executed += 1

    def update_wl_ln_f(self) -> None:
        """Reduce the modification factor and reset stage visit counts."""
        self.lsmc.wl_ln_f *= self.config.stage_reduction_factor
        self.lsmc.reset_visit_counts()

    def fix_bias(self) -> None:
        """Reset the modification factor and reset stage visit counts."""
        self.lsmc.wl_ln_f = 0.0
        self.lsmc.reset_visit_counts()

    def status(self) -> str:
        if self.lsmc.wl_ln_f == 0.0:
            return f"dF={self.delta_F:.6f}"
        return f"ln(f)={self.lsmc.wl_ln_f:.10f}"

    def save_result(self, outdir: str | Path) -> None:
        os.makedirs(outdir, exist_ok=True)
        np.savez_compressed(
            Path(outdir) / "results.npz",
            wl_ln_f=self.lsmc.wl_ln_f,
            delta_F=self.delta_F,
            delta_F_hist=np.array(self.delta_F_hist),
            bias_weights=np.array(self.lsmc.bias_weights),
            visit_counts=np.array(self.lsmc.visit_counts),
            batches_executed=self.batches_executed,
            production_batches_executed=self.production_batches_executed,
        )
