import numpy as np

from hpmc.sim import SimConfig
from hpmc.sim_utils import OutputConfig, save_sample_plot, save_summary_plots


class FakeEngine:
    min_M = -1
    max_M = 1
    bias_weights = np.array([-1.0, 0.0, -2.0])


def test_save_summary_plots_accepts_engine(monkeypatch):
    plots = []
    monkeypatch.setattr(
        "hpmc.sim_utils.save_1d_plot",
        lambda *args, **kwargs: plots.append((args, kwargs)),
    )

    save_summary_plots(FakeEngine(), "output")

    assert len(plots) == 2
    np.testing.assert_array_equal(plots[0][0][0], [-1, 0, 1])
    np.testing.assert_array_equal(plots[0][0][1], [-1.0, 0.0, -2.0])
    np.testing.assert_allclose(plots[1][0][1], np.exp([-1.0, 0.0, -2.0]))


def test_save_sample_plot_accepts_free_energy_data(monkeypatch):
    plots = []
    monkeypatch.setattr(
        "hpmc.sim_utils.save_1d_plot",
        lambda *args, **kwargs: plots.append((args, kwargs)),
    )

    filename = save_sample_plot(
        [0.1, 0.2, 0.3, 0.4],
        SimConfig(sweeps_per_batch=10),
        OutputConfig(plot_from=2, e_scale=100, benchmark_e=None),
        "output",
        batch=5,
    )

    assert filename == "output/convergence_batch_5.png"
    np.testing.assert_array_equal(plots[0][0][0], [20, 30, 40])
    np.testing.assert_allclose(plots[0][0][1], [30, 40])
    assert plots[0][1]["hline"] is None
