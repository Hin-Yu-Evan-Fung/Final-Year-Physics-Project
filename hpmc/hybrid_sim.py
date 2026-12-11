import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

from hpmc import LSMCEngine
from hpmc.sim import SimConfig
from hpmc.utils.math import log_sum_exp


@dataclass
class HybridSimConfig:
    initial_ln_f: float = 1.0
    target_ln_f: float = 1.0e-7
    flatness_tolerance: float = 0.2
    stage_reduction_factor: float = 0.5


class HybridSim:
    """Track Wang-Landau and TMMC state and operations for a simulation run."""

    def __init__(
        self,
        engine: LSMCEngine,
        sim_config: SimConfig,
        config: HybridSimConfig | None = None,
    ):
        self.lsmc = engine
        self.sim_config = sim_config
        self.config = config or HybridSimConfig()

        self.lsmc.wl_ln_f = self.config.initial_ln_f
        self.delta_F = 0.0
        self.delta_F_hist: list[float] = []
        self.batches_executed = 0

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

    def fix_bias(self) -> None:
        """Reset the modification factor and reset stage visit counts."""
        self.lsmc.wl_ln_f = 0.0
        self.lsmc.reset_visit_counts()

    def _tmmc_calc_bias(self, max_band=4, n_sweeps=20, tol=1e-12) -> np.ndarray:
        """Calculate bias using the TMMC method"""
        C = self.lsmc.collection_matrix
        N = C.shape[0]

        # Calculate transition matrix
        row_sums = C.sum(axis=1, keepdims=True)
        P = np.divide(C, row_sums, out=np.zeros_like(C, dtype=np.float64))

        # Find upper-triangle pairs (i < j) with bidirectional transitions
        i_idx, j_idx = np.where(np.triu((C > 0) & (C.T > 0), k=1))
        K = len(i_idx)

        if K == 0:
            return np.zeros(N)

        # Build sparse incidence matrix A (K x M)
        edge_idx = np.arange(K)
        rows = np.concatenate([edge_idx, edge_idx])
        cols = np.concatenate([i_idx, j_idx])
        vals = np.concatenate([-np.ones(K), np.ones(K)])
        A = csr_matrix((vals, (rows, cols)), shape=(K, N))

        # Compute log-ratios and inverse-variance weights (w^2 = harmonic mean of the counts)
        b = np.log(P[i_idx, j_idx]) - np.log(P[j_idx, i_idx])
        w_sq = (C[i_idx, j_idx] * C[j_idx, i_idx]) / (C[i_idx, j_idx] + C[j_idx, i_idx])
        W_sq = diags(w_sq)

        # Form L = A^T W^2 A and y = A^T W^2 b
        L = (A.T @ W_sq @ A).tolil()
        y = A.T @ (w_sq * b)

        # Pin reference bin and solve
        ref_bin = np.argmax(row_sums)
        L[ref_bin, :] = 0.0
        L[:, ref_bin] = 0.0
        L[ref_bin, ref_bin] = 1.0
        y[ref_bin] = 0.0

        ln_pi = spsolve(L.tocsr(), y)
        ln_pi -= np.max(ln_pi)
        return ln_pi

    def _calculate_free_energy(
        self,
        m_off: int,
        n_particles: int,
    ) -> float:
        """Calculates free energy difference based on visit counts and bias weights"""
        ln_g = np.array(self.lsmc.bias_weights, dtype=np.float64, copy=True)

        # Calculate log(Z) directly to avoid underflow/overflow issues
        log_Z_fcc = log_sum_exp(ln_g[:m_off])
        log_Z_hcp = log_sum_exp(ln_g[m_off + 1 :])

        # delta_F = -ln(Z_hcp / Z_fcc)
        return -(log_Z_hcp - log_Z_fcc) / n_particles

    def record_batch(self, m_off: int, n_particles: int) -> None:
        """Record batch done"""
        self.batches_executed += 1
        self.lsmc.set_bias_weights(self._tmmc_calc_bias())
        self.delta_F = self._calculate_free_energy(m_off, n_particles)
        self.delta_F_hist.append(self.delta_F)

    def status(self) -> str:
        return f"dF={self.delta_F:.6f}"

    def save_result(self, outdir: str | Path) -> None:
        os.makedirs(outdir, exist_ok=True)
        np.savez_compressed(
            Path(outdir) / "results.npz",
            wl_ln_f=self.lsmc.wl_ln_f,
            delta_F=self.delta_F,
            delta_F_hist=np.array(self.delta_F_hist),
            bias_weights=np.array(self.lsmc.bias_weights),
            batches_executed=self.batches_executed,
        )
