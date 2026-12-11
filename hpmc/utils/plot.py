import os
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.figure import Figure


def create_timestamped_dir(base_dir: str = ".", prefix: str = "run") -> str:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = os.path.join(base_dir, f"{prefix}_{timestamp}")
    os.makedirs(outdir, exist_ok=True)
    return outdir


def save_1d_plot(
    x: np.ndarray,
    y: np.ndarray,
    filepath: str,
    title: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    hline: tuple[float, str] | None = None,
    grid: bool = False,
    dpi: int = 150,
) -> None:
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(x, y, color="blue", label="Current Estimate")

    if hline is not None:
        y_val, label = hline
        ax.axhline(y=y_val, color="red", linestyle="--", label=label)
        ax.legend()

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if grid:
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.savefig(filepath, dpi=dpi)


def save_2d_matrix_plot(
    matrix: np.ndarray,
    filepath: str,
    title: str,
    xlabel: str,
    ylabel: str,
    colorbar_label: str = "Count",
    dpi: int = 150,
) -> None:
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")

    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    image = ax.imshow(
        matrix,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(image, ax=ax, label=colorbar_label)
    fig.tight_layout()
    fig.savefig(filepath, dpi=dpi)
