import time
from dataclasses import dataclass
from typing import Self

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)


@dataclass
class SimConfig:
    sweeps_per_batch: int = 1_000
    training_batches: int = 30_000
    production_batches: int = 50_000

    @property
    def total_batches(self) -> int:
        return self.training_batches + self.production_batches


@dataclass
class LSMCConfig:
    min_m: int = -130
    max_m: int = 130
    max_disp: float = 0.1

    @property
    def m_off(self) -> int:
        return -self.min_m


class SimProgress:
    """Display generic batch progress without owning simulation state."""

    def __init__(
        self,
        total_batches: int,
        label: str = "Simulating",
        print_interval: int = 10,
        console: Console | None = None,
    ):
        if total_batches < 0:
            raise ValueError("total_batches must be non-negative")
        if print_interval < 1:
            raise ValueError("print_interval must be positive")

        self.total_batches = total_batches
        self.label = label
        self.print_interval = print_interval
        self.console = console or Console()

        self.batches_completed = 0
        self.start_time = 0.0
        self._end_time: float | None = None
        self._status: str | None = None
        self._last_reported = 0
        self._progress: Progress | None = None
        self._task_id = None

    def __enter__(self) -> Self:
        self.start_time = time.perf_counter()
        if self.console.is_terminal:
            self._progress = Progress(
                TextColumn("[bold blue]{task.description}"),
                BarColumn(bar_width=40),
                TaskProgressColumn(),
                MofNCompleteColumn(),
                TimeRemainingColumn(),
                console=self.console,
            )
            self._progress.start()
            self._task_id = self._progress.add_task(
                self.label, total=self.total_batches
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._end_time = time.perf_counter()
        if self._progress is not None:
            self._progress.stop()
        elif self._last_reported != self.batches_completed:
            self._print_status()
        return False

    @property
    def elapsed_time(self) -> float:
        end_time = self._end_time or time.perf_counter()
        return end_time - self.start_time if self.start_time else 0.0

    @property
    def batches_per_second(self) -> float:
        return self.batches_completed / max(self.elapsed_time, 1e-6)

    def advance(self, status: str | None = None) -> None:
        """Record one completed batch and update the progress display."""
        self.batches_completed += 1
        if status is not None:
            self._status = status

        if self._progress is not None:
            assert self._task_id is not None, "TaskID has to be defined"
            description = self.label
            if self._status:
                description += f" ({self._status})"
            self._progress.update(
                self._task_id,
                advance=1,
                description=description,
            )
        elif (
            self.batches_completed % self.print_interval == 0
            or self.batches_completed == self.total_batches
        ):
            self._print_status()

    def set_total(self, total_batches: int) -> None:
        """Adjust the batch total when a run ends early."""
        if total_batches < self.batches_completed:
            raise ValueError("total_batches cannot be less than batches_completed")
        self.total_batches = total_batches
        if self._progress is not None:
            assert self._task_id is not None, "TaskID has to be defined"
            self._progress.update(self._task_id, total=total_batches)

    def _print_status(self) -> None:
        message = (
            f"{self.label}: {self.batches_completed:,}/{self.total_batches:,} "
            f"batches ({self.batches_per_second:.1f} batches/s)"
        )
        if self._status:
            message += f" | {self._status}"
        self.console.print(message)
        self._last_reported = self.batches_completed
