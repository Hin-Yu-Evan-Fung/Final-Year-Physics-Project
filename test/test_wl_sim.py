import numpy as np

from hpmc.sim import LSMCConfig, SimConfig
from hpmc.sphere_sim import LatticeConfig, SystemConfig
from hpmc.wl_sim import WLSim, WLSimConfig
from scripts import run_wl_sim


class FakeLSMCEngine:
    def __init__(self):
        self.visit_counts = np.array([9, 10, 11], dtype=np.uint64)
        self.bias_weights = np.array([1.0, 3.0, 2.0])
        self.wl_ln_f = 0.0
        self.min_M = -1
        self.max_M = 1

    def set_bias_weights(self, weights):
        self.bias_weights = np.array(weights)

    def reset_visit_counts(self):
        self.visit_counts[:] = 0


def test_advanced_requires_flat_counts_and_reduces_wl_factor():
    engine = FakeLSMCEngine()
    wl = WLSim(
        engine,
        SimConfig(training_batches=5, production_batches=0, sweeps_per_batch=10),
        WLSimConfig(
            initial_ln_f=0.8,
            target_ln_f=0.2,
            flatness_tolerance=0.2,
            stage_reduction_factor=0.25,
        ),
    )

    engine.visit_counts[:] = [0, 10, 11]
    assert not wl.advanced()
    assert engine.wl_ln_f == 0.8
    np.testing.assert_array_equal(engine.visit_counts, [0, 10, 11])

    engine.visit_counts[:] = [9, 10, 11]
    assert wl.advanced()
    assert engine.wl_ln_f == 0.2
    np.testing.assert_array_equal(engine.visit_counts, [0, 0, 0])


def test_record_batch_only_collects_production_data(tmp_path):
    engine = FakeLSMCEngine()
    wl = WLSim(
        engine,
        SimConfig(training_batches=2, production_batches=0),
        WLSimConfig(initial_ln_f=0.1, target_ln_f=0.1),
    )

    wl.record_training_batch()
    assert wl.delta_F_hist == []
    assert wl.production_batches_executed == 0

    wl.fix_bias()
    assert engine.wl_ln_f == 0.0
    np.testing.assert_array_equal(engine.visit_counts, [0, 0, 0])
    np.testing.assert_array_equal(engine.bias_weights, [-2.0, 0.0, -1.0])
    engine.visit_counts[:] = [10, 5, 8]
    wl.record_production_batch(m_off=1, n_particles=2)

    assert wl.batches_executed == 2
    assert wl.production_batches_executed == 1
    assert len(wl.delta_F_hist) == 1
    assert np.isfinite(wl.delta_F)

    wl.save_result(tmp_path)
    with np.load(tmp_path / "results.npz") as result:
        assert result["wl_ln_f"] == 0.0
        assert result["target_ln_f"] == 0.1
        assert result["production_batches_executed"] == 1


class FakeRunEngine(FakeLSMCEngine):
    def __init__(self, state_a, state_b, min_m, max_m, seed):
        super().__init__()
        self.bias_weights[:] = 0.0
        self.visit_counts[:] = 0

    def run_batch(self, sweeps, max_disp):
        if self.wl_ln_f != 0.0:
            self.bias_weights[0] += self.wl_ln_f
        self.visit_counts[:] = [9, 10, 11]


class FakeUnflatRunEngine(FakeRunEngine):
    def run_batch(self, sweeps, max_disp):
        if self.wl_ln_f != 0.0:
            self.bias_weights[0] += self.wl_ln_f
        self.visit_counts[:] = [0, 10, 11]


class FakeState:
    def n(self):
        return 216


def test_runner_only_enters_production_after_reaching_target(tmp_path, monkeypatch):
    monkeypatch.setattr(
        run_wl_sim, "build_sphere_state", lambda system, lattice: FakeState()
    )
    monkeypatch.setattr(run_wl_sim.hpmc, "LSMCEngine", FakeRunEngine)
    monkeypatch.setattr(run_wl_sim, "save_summary_plots", lambda wl, outdir: None)
    monkeypatch.setattr(
        run_wl_sim, "print_summary", lambda *args, **kwargs: None
    )

    config = run_wl_sim.Config(
        system=SystemConfig(),
        lattice_1=LatticeConfig(),
        lattice_2=LatticeConfig(),
        simulation=SimConfig(
            training_batches=5,
            production_batches=2,
            sweeps_per_batch=10,
        ),
        engine=LSMCConfig(min_m=-1, max_m=1, max_disp=0.1),
        wl=WLSimConfig(
            initial_ln_f=0.8,
            target_ln_f=0.1,
            flatness_tolerance=0.2,
            stage_reduction_factor=0.25,
        ),
        output=run_wl_sim.OutputConfig(print_int=100, sample_int=100),
    )

    run_wl_sim.run_sim(seed=7, base_dir=str(tmp_path), config=config)

    with np.load(tmp_path / "seed_7" / "results.npz") as result:
        assert result["batches_executed"] == 4
        assert result["production_batches_executed"] == 2
        assert result["wl_ln_f"] == 0.0
        assert result["target_ln_f"] == 0.1
        np.testing.assert_array_equal(result["bias_weights"], [0.0, -1.0, -1.0])
        np.testing.assert_array_equal(result["total_visit_counts"], [9, 10, 11])


def test_runner_forces_production_after_training_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(
        run_wl_sim, "build_sphere_state", lambda system, lattice: FakeState()
    )
    monkeypatch.setattr(run_wl_sim.hpmc, "LSMCEngine", FakeUnflatRunEngine)
    monkeypatch.setattr(run_wl_sim, "save_summary_plots", lambda wl, outdir: None)
    monkeypatch.setattr(run_wl_sim, "print_summary", lambda *args, **kwargs: None)

    config = run_wl_sim.Config(
        system=SystemConfig(),
        lattice_1=LatticeConfig(),
        lattice_2=LatticeConfig(),
        simulation=SimConfig(
            training_batches=2,
            production_batches=1,
            sweeps_per_batch=10,
        ),
        engine=LSMCConfig(min_m=-1, max_m=1, max_disp=0.1),
        wl=WLSimConfig(
            initial_ln_f=0.8,
            target_ln_f=0.1,
            flatness_tolerance=0.2,
            stage_reduction_factor=0.25,
        ),
        output=run_wl_sim.OutputConfig(print_int=100, sample_int=100),
    )

    run_wl_sim.run_sim(seed=7, base_dir=str(tmp_path), config=config)

    with np.load(tmp_path / "seed_7" / "results.npz") as result:
        assert result["batches_executed"] == 3
        assert result["production_batches_executed"] == 1
        assert result["wl_ln_f"] == 0.0
