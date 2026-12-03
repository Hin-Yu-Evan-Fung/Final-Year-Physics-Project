import numpy as np

from hpmc.sim import SimConfig
from hpmc.wl_sim import WLSim, WLSimConfig


class FakeLSMCEngine:
    def __init__(self):
        self.visit_counts = np.array([9, 11], dtype=np.uint64)
        self.bias_weights = np.array([1.0, 3.0])
        self.wl_ln_f = 0.0
        self.min_M = -1
        self.max_M = 0

    def set_bias_weights(self, weights):
        self.bias_weights = np.array(weights)

    def reset_visit_counts(self):
        self.visit_counts[:] = 0


def test_wl_config_controls_initial_factor_flatness_and_stage_reduction():
    engine = FakeLSMCEngine()
    wl = WLSim(
        engine,
        SimConfig(batches=5, sweeps_per_batch=10),
        WLSimConfig(
            initial_ln_f=0.8,
            flatness_tolerance=0.2,
            stage_reduction_factor=0.25,
        ),
        measure_free_energy=False,
    )

    assert engine.wl_ln_f == 0.8
    assert wl.is_visit_counts_flat()

    wl.normalize_bias_weights()
    np.testing.assert_array_equal(engine.bias_weights, [-2.0, 0.0])

    wl.advance_wl_stage()
    assert engine.wl_ln_f == 0.2
    np.testing.assert_array_equal(wl.total_visit_counts, [9, 11])
    np.testing.assert_array_equal(engine.visit_counts, [0, 0])


def test_wl_record_batch_tracks_batches_without_free_energy():
    wl = WLSim(
        FakeLSMCEngine(),
        SimConfig(batches=2),
        measure_free_energy=False,
    )

    wl.record_batch(m_off=1, n_particles=2)

    assert wl.batches_executed == 1
    assert wl.delta_F_hist == []
    assert np.isnan(wl.delta_F)
