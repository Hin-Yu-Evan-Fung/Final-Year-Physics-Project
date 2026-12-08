import numpy as np

from hpmc.sim import SimConfig
from hpmc.wl_sim import WLSim, WLSimConfig


class FakeLSMCEngine:
    def __init__(self):
        self.visit_counts = np.array([9, 11, 10], dtype=np.uint64)
        self.bias_weights = np.array([1.0, 3.0, 2.0])
        self.wl_ln_f = 0.0
        self.min_M = -1
        self.max_M = 0

    def set_bias_weights(self, weights):
        self.bias_weights = np.array(weights)

    def reset_visit_counts(self):
        self.visit_counts[:] = 0


def test_wl_config_controls_wl_ln_f_update():
    engine = FakeLSMCEngine()
    wl = WLSim(
        engine,
        SimConfig(max_training_batches=5, production_batches=5, sweeps_per_batch=10),
        WLSimConfig(
            initial_ln_f=0.8,
            flatness_tolerance=0.2,
            stage_reduction_factor=0.25,
        ),
    )

    assert engine.wl_ln_f == 0.8
    assert wl.is_visit_counts_flat()

    wl.normalize_bias_weights()
    np.testing.assert_array_equal(engine.bias_weights, [-2.0, 0.0, -1.0])

    wl.update_wl_ln_f()
    assert engine.wl_ln_f == 0.2
    np.testing.assert_array_equal(engine.visit_counts, [0, 0, 0])


def test_wl_record_batch_tracks_batches_without_free_energy():
    wl = WLSim(
        FakeLSMCEngine(),
        SimConfig(max_training_batches=5, production_batches=5),
    )

    wl.record_batch(m_off=1, n_particles=2)

    assert wl.batches_executed == 1
    assert wl.delta_F_hist == []
