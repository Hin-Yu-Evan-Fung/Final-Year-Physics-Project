from io import StringIO

from rich.console import Console

from hpmc.sim import SimProgress


def test_noninteractive_progress_prints_periodic_status_and_messages():
    output = StringIO()
    console = Console(file=output, force_terminal=False)

    with SimProgress(
        total_batches=3,
        label="WL",
        print_interval=2,
        console=console,
    ) as progress:
        progress.advance()
        progress.advance(status="ln(f)=0.1")
        progress.console.print("Converged")
        progress.advance()

    result = output.getvalue()
    assert "WL: 2/3 batches" in result
    assert "ln(f)=0.1" in result
    assert "Converged" in result
    assert "WL: 3/3 batches" in result
    assert progress.batches_completed == 3
    assert progress.elapsed_time >= 0


def test_noninteractive_progress_reports_partial_run_on_exit():
    output = StringIO()
    console = Console(file=output, force_terminal=False)

    with SimProgress(
        total_batches=10,
        print_interval=5,
        console=console,
    ) as progress:
        progress.advance()

    assert "Simulating: 1/10 batches" in output.getvalue()
