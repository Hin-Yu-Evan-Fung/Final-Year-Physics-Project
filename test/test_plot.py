import numpy as np
import pytest

from hpmc.utils.plot import save_2d_matrix_plot


def test_save_2d_matrix_plot_creates_image(tmp_path):
    filepath = tmp_path / "collection.png"

    save_2d_matrix_plot(
        np.array([[0.0, 1.0], [2.0, 3.0]]),
        str(filepath),
        "Collection matrix",
        "Destination macrostate M",
        "Starting macrostate M",
    )

    assert filepath.is_file()
    assert filepath.stat().st_size > 0


def test_save_2d_matrix_plot_rejects_non_matrix_input(tmp_path):
    with pytest.raises(ValueError, match="two-dimensional"):
        save_2d_matrix_plot(
            np.array([0.0, 1.0]),
            str(tmp_path / "invalid.png"),
            "Collection matrix",
            "Destination macrostate M",
            "Starting macrostate M",
        )
