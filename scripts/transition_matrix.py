import os
import matplotlib.pyplot as plt
import numpy as np
import random
from collections import deque


import hpmc
from hpmc.utils.lattice import generate_lattice
from hpmc.sim import SimConfig, SimProgress
from hpmc.utils.plot import save_1d_plot

"""TMMC-only experiment with progressive bias estimation.

Collect unbiased proposal counts while sampling with the current bias. Fit
log-probability differences on every connected graph of reciprocal transitions.
Until those graphs connect, their relative offsets and unsampled-bin weights
are exploration guesses, not measured equilibrium probabilities.
"""

# %% 1. Simulation settings (Standard result at density 0.7778)
radius = 0.5

# Match the density conversion used in scripts/run_sim.py.
reduced_density = 0.7778
packing_fraction = (
    reduced_density
    * np.sqrt(2)
    * (4.0 / 3.0)
    * np.pi
    * radius**3
)

nx, ny, nz = 6, 6, 6

min_M, max_M = -150, 150

seed = random.randint(0,10000)
sweeps_per_batch = 1000
max_disp = 0.1


# %% 2. Generates FCC and HCP states
def make_state(lattice_type: str) -> hpmc.State:
    x, y, z, box = generate_lattice(
        packing_fraction,
        radius,
        lattice_type,
        nx,
        ny,
        nz,
    )

    cfg = hpmc.SphereConfig(radius=radius)
    lat = hpmc.Lattice.from_box_lengths(box[0], box[1], box[2])
    state = hpmc.State(cfg, lat)
    state.set_coords(x, y, z)

    assert state.count_all_overlaps() == 0, (
        f"Initial {lattice_type.upper()} configuration contains overlaps"
    )

    return state

fcc = make_state("fcc")
hcp = make_state("hcp")

n_particles = fcc.n()

assert n_particles == hcp.n()
assert n_particles == nx * ny * nz


# %% 3. Create the LSMC engine
engine = hpmc.LSMCEngine(
    fcc,
    hcp,
    min_M,
    max_M,
    seed=seed,
)

engine.wl_ln_f = 0.0 # Set to non-zero to enable W-L method

macrostates = np.arange(min_M,max_M+1)

n_bins = len(macrostates)

engine.set_bias_weights(np.zeros(n_bins, dtype=np.float64))

# Tests the number of attempted moves matches sum of the values in the collection matrix, check values are valid, shape is correct

def test_collection_matrix(collection,expected_attempts):
    assert collection.shape == (n_bins, n_bins)
    assert np.all(np.isfinite(collection))
    assert np.all(collection >= 0)
    assert collection.sum() == expected_attempts
    return 0

# %% Plot collection counts and attempts per macrostate
def plot_collection(collection):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    extent = [
        min_M - 0.5, max_M + 0.5,
        min_M - 0.5, max_M + 0.5,
    ]

    image = axes[0].imshow(
        np.log1p(collection),
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
    )

    axes[0].set_xlabel("Destination macrostate M")
    axes[0].set_ylabel("Starting macrostate M")
    axes[0].set_title("Collection matrix")
    fig.colorbar(image, ax=axes[0], label="ln(1 + count)")

    axes[1].plot(macrostates, collection.sum(axis=1))
    axes[1].set_xlabel("Starting macrostate M")
    axes[1].set_ylabel("Recorded attempts")
    axes[1].set_title("Attempts per macrostate")

    fig.tight_layout()
    plt.show()

    return 0

# %% Plots a matrix as a heatmap
def plot_matrix(collection: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(
        collection,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_xlabel("Column index j")
    ax.set_ylabel("Row index i")
    ax.set_title("Collection matrix C[i, j]")

    fig.colorbar(image, ax=ax, label="Count")
    fig.tight_layout()
    plt.show()

# %% Check whether the bias function can be approximated from collection matrix, otherwise run another batch

def run_collection_batch() -> np.ndarray:
    engine.run_batch(
    sweeps=sweeps_per_batch,
    max_disp=max_disp,
    )

    macrostates = np.arange(min_M, max_M + 1)

    return np.array([
        [engine.collection_count(i, j) for j in macrostates]
        for i in macrostates
    ], dtype=np.float64)

# Calculates the transition matrix from collection, keeps unsampled rows as 0
def calculate_transition_matrix(collection: np.ndarray) -> np.ndarray:
    counts = np.asarray(collection, dtype=np.float64)

    if (
        counts.ndim != 2
        or counts.shape[0] != counts.shape[1]
        or counts.shape[0] == 0
    ):
        raise ValueError("Collection matrix must be nonempty and square")

    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Collection counts must be finite and nonnegative")

    row_totals = counts.sum(axis=1)

    if not np.all(np.isfinite(row_totals)):
        raise ValueError("Collection row totals are not finite")

    T = np.zeros_like(counts)

    np.divide(
        counts,
        row_totals[:, None],
        out=T,
        where=row_totals[:, None] > 0,
    )

    return T

def reciprocal_components(counts, min_pair_count=5):
    """Find connected components using all sufficiently sampled move sizes."""
    if min_pair_count < 1:
        raise ValueError("Minimum reciprocal count must be at least one")

    reciprocal = (counts >= min_pair_count) & (counts.T >= min_pair_count)
    np.fill_diagonal(reciprocal, False)
    visited = np.zeros(len(counts), dtype=bool)
    components = []

    for root in range(len(counts)):
        if visited[root] or not np.any(reciprocal[root]):
            continue

        visited[root] = True
        pending = [root]
        members = []
        while pending:
            current = pending.pop()
            members.append(current)
            for neighbour in np.flatnonzero(reciprocal[current]):
                if not visited[neighbour]:
                    visited[neighbour] = True
                    pending.append(neighbour)

        components.append(np.array(sorted(members), dtype=int))

    return reciprocal, components


def calculate_bias(
    collection, previous_bias, previously_estimated, min_pair_count=5
):
    """Fit measured bias differences; join disconnected regions provisionally.

    The returned masks describe local support only. Separate components do not
    have a measured relative offset, even if every bin has a supported weight.
    """
    counts = np.asarray(collection, dtype=np.float64)
    # Validate counts and include ALL proposals in the row denominators.
    calculate_transition_matrix(counts)
    row_totals = counts.sum(axis=1)
    size = len(counts)

    bias = np.array(previous_bias, dtype=np.float64, copy=True)
    previously_estimated = np.asarray(previously_estimated, dtype=bool)
    if bias.shape != (size,) or previously_estimated.shape != (size,):
        raise ValueError("Bias and support mask must match the collection matrix")
    if not np.all(np.isfinite(bias)):
        raise ValueError("Previous bias must be finite")

    reciprocal, components = reciprocal_components(counts, min_pair_count)
    if not components:
        raise RuntimeError("Waiting for a sufficiently sampled reciprocal pair")

    estimated = np.zeros(size, dtype=bool)
    local_biases = []
    edge_i, edge_j = np.where(np.triu(reciprocal, k=1))

    for members in components:
        in_component = np.zeros(size, dtype=bool)
        in_component[members] = True
        selected = in_component[edge_i] & in_component[edge_j]
        i, j = edge_i[selected], edge_j[selected]

        # Anchor the first member at zero while fitting internal differences.
        columns = np.full(size, -1, dtype=int)
        columns[members[1:]] = np.arange(len(members) - 1)
        A = np.zeros((len(i), len(members) - 1))
        equations = np.arange(len(i))
        free_i = columns[i] >= 0
        free_j = columns[j] >= 0
        A[equations[free_i], columns[i[free_i]]] = -1.0
        A[equations[free_j], columns[j[free_j]]] = 1.0

        # b[j] - b[i] = log(T[i,j]) - log(T[j,i]).
        differences = (
            np.log(counts[i, j]) - np.log(row_totals[i])
            - np.log(counts[j, i]) + np.log(row_totals[j])
        )

        # Approximate count-based weighting, not a full uncertainty estimate.
        weights = np.sqrt(1.0 / (1.0 / counts[i, j] + 1.0 / counts[j, i]))
        weights /= weights.max()
        fitted, _, rank, _ = np.linalg.lstsq(
            A * weights[:, None], differences * weights, rcond=None
        )
        if rank != len(members) - 1:
            raise RuntimeError("Transition fit is numerically rank deficient")

        local_bias = np.concatenate(([0.0], fitted))
        local_biases.append(local_bias)
        estimated[members] = True

    # Choose one global reference for the first component. Its absolute offset
    # is arbitrary; only differences within and between regions affect moves.
    first = components[0]
    bias[first] = local_biases[0] - local_biases[0].max()
    aligned = np.zeros(size, dtype=bool)
    aligned[first] = True
    remaining = set(range(1, len(components)))

    # EXPLORATION GUESS: join each remaining region to the nearest fitted bin
    # already placed. Match those two values instead of matching local peaks.
    # For separated intervals, these are their facing boundaries. This changes
    # only a component's constant offset, preserving every fitted difference.
    # It does NOT turn the guessed connection into measured transition data.
    while remaining:
        placed = np.flatnonzero(aligned)
        choices = []
        for number in sorted(remaining):
            members = components[number]
            distances = np.abs(members[:, None] - placed[None, :])
            local_index, placed_index = np.unravel_index(
                np.argmin(distances), distances.shape
            )
            choices.append((
                int(distances[local_index, placed_index]),
                number, int(local_index), int(placed[placed_index]),
            ))

        _, number, local_index, neighbour = min(choices)
        members = components[number]
        offset = bias[neighbour] - local_biases[number][local_index]
        bias[members] = local_biases[number] + offset
        aligned[members] = True
        remaining.remove(number)

    learned = previously_estimated | estimated
    # Cumulative counts and a fixed threshold mean measured components persist.
    # Only bins without local support receive interpolated/flat guesses.
    provisional = np.flatnonzero(~learned)
    supported = np.flatnonzero(learned)
    bias[provisional] = np.interp(provisional, supported, bias[supported])

    if not np.all(np.isfinite(bias)):
        raise RuntimeError("Bias contains invalid values")
    bias -= bias.max()
    return bias, estimated, learned


def check_convergence(
    history,
    reference_index,
    window=20,
    tolerance=0.1,
    min_recent_attempts=100,
    min_pair_count=5,
    min_round_trips=2,
):
    """Conservative practical checks, not an uncertainty/convergence proof.

    Each history entry is (counts, bias, fully_connected, round_trips).
    Checks use a recent window so stale cumulative counts cannot pass them.
    """
    if window < 1 or tolerance <= 0 or min_recent_attempts < 1:
        raise ValueError("Convergence window, tolerance and counts must be positive")
    if min_round_trips < 1:
        raise ValueError("At least one recent round trip is required")
    if len(history) < window + 1:
        return False, f"collecting convergence history ({len(history)}/{window + 1})"

    recent = list(history)[-(window + 1):]
    if not all(entry[2] for entry in recent):
        return False, "full range has not remained connected throughout the window"

    counts = recent[-1][0] - recent[0][0]
    if np.any(counts < 0):
        return False, "collection counts were reset; restart convergence history"
    minimum = float(counts.sum(axis=1).min())
    if minimum < min_recent_attempts:
        return False, f"recent minimum attempts/bin = {minimum:.0f} < {min_recent_attempts}"

    _, components = reciprocal_components(counts, min_pair_count)
    if len(components) != 1 or len(components[0]) != len(counts):
        return False, "recent reciprocal transitions do not connect the entire range"

    # Compare b(M) - b(reference), not arbitrarily shifted absolute weights.
    biases = np.stack([entry[1] for entry in recent])
    if not np.all(np.isfinite(biases)):
        return False, "nonfinite bias in convergence history"
    relative = biases - biases[:, reference_index, None]
    drift = float(np.ptp(relative, axis=0).max())
    trips = recent[-1][3] - recent[0][3]
    message = (
        f"max relative-bias variation = {drift:.4g} (limit {tolerance}), "
        f"recent sampled round trips = {trips}/{min_round_trips}"
    )
    return drift <= tolerance and trips >= min_round_trips, message


def observe_round_trip(M, left_threshold, right_threshold, anchor, crossed, trips):
    """Count left-right-left (or reverse) using batch-end observations.

    Crossings within a batch can be missed, so this is conservative evidence
    of travel, not an exact count of particle-level lattice switches.
    """
    side = -1 if M <= left_threshold else 1 if M >= right_threshold else 0
    if side:
        if anchor is None:
            anchor = side
        elif side != anchor:
            crossed = True
        elif crossed:
            trips += 1
            crossed = False
    return anchor, crossed, trips


# %% Main bias-update loop
max_batches = 1000000
bias_history = []
learned = np.zeros(n_bins, dtype=bool)

# Initial diagnostic settings; agreement across independent runs is still needed.
convergence_window = 100
bias_tolerance = 0.1  # Natural-log units relative to M = 0.
min_recent_attempts = 100
min_recent_round_trips = 2
convergence_history = deque(maxlen=convergence_window + 1)
reference_index = -min_M
left_threshold = min_M + 0.1 * (max_M - min_M)
right_threshold = max_M - 0.1 * (max_M - min_M)
trip_anchor = None
trip_crossed = False
round_trips = 0
convergence_reached = False

# The loop controls the TMMC updates; SimProgress only reports run progress.
cfg = SimConfig(
    sweeps_per_batch=sweeps_per_batch,
    training_batches=max_batches,
    production_batches=0,
)
outdir = f"tmmc_seed_{seed}"
os.makedirs(outdir, exist_ok=True)
with SimProgress(
    total_batches=cfg.total_batches,
    label="TMMC training",
    print_interval=10,
) as progress:
    for batch in range(1, max_batches + 1):
        # Continue from the current states using the current bias.
        collection = run_collection_batch()
        progress.advance(status=f"M={engine.M}")
        trip_anchor, trip_crossed, round_trips = observe_round_trip(
            engine.M, left_threshold, right_threshold,
            trip_anchor, trip_crossed, round_trips,
        )

        # Counts accumulate across batches.
        expected_attempts = batch * sweeps_per_batch * n_particles
        test_collection_matrix(collection, expected_attempts)

        row_totals = collection.sum(axis=1)
        sampled = np.count_nonzero(row_totals > 0)

        print(
            f"Batch {batch}: "
            f"{sampled}/{n_bins} rows sampled, "
            f"M = {engine.M}"
        )
        T = calculate_transition_matrix(collection)

        np.savez_compressed(
            "tmmc_diagnostics.npz",
            collection=collection,
            bias=np.array(engine.bias_weights, copy=True),
            macrostates=macrostates,
            batch=batch,
            M=engine.M,
        )
        try:
            bias, estimated, learned = calculate_bias(
                collection,
                previous_bias=engine.bias_weights,
                previously_estimated=learned,
            )
        except (RuntimeError, np.linalg.LinAlgError) as error:
            # Keep the previous weights and continue collecting.
            print(f"Bias unchanged: {error}")
            convergence_history.clear()
            continue

        engine.set_bias_weights(bias)
        bias_history.append(bias.copy())

        _, components = reciprocal_components(collection)
        print(f"Locally estimated bins: {np.count_nonzero(estimated)}/{n_bins}")
        for members in components:
            print(
                f"  Component: {macrostates[members[0]]} to "
                f"{macrostates[members[-1]]} ({len(members)} bins)"
            )
        if len(components) > 1:
            print("  Boundary-aligned component offsets are provisional until connecting data arrives")
        if np.all(estimated) and len(components) == 1:
            print("  Full range connected; convergence still needs checking")

        print(f"Applied bias update {len(bias_history)}")

        fully_connected = len(components) == 1 and len(components[0]) == n_bins
        convergence_history.append(
            (collection.copy(), bias.copy(), fully_connected, round_trips)
        )
        convergence_reached, reason = check_convergence(
            convergence_history,
            reference_index,
            window=convergence_window,
            tolerance=bias_tolerance,
            min_recent_attempts=min_recent_attempts,
            min_round_trips=min_recent_round_trips,
        )
        print(f"Convergence check: {reason}")
        if convergence_reached:
            print("Practical stopping criteria met. Bias frozen; validate separately.")
            np.savez_compressed(
            "converged_bias.npz",
            bias_weights=np.array(engine.bias_weights, copy=True),
            min_M=min_M,
            max_M=max_M,
            radius=radius,
            packing_fraction=packing_fraction,
            nx=nx,
            ny=ny,
            nz=nz,
            lattice_a="fcc",
            lattice_b="hcp",
            seed=seed,
            convergence_checks_passed=True,
            )
            print("Saved converged_bias.npz")
            break

if convergence_reached:
    m_axis = np.arange(min_M, max_M + 1, dtype=np.int32)
    save_1d_plot(
        m_axis,
        np.array(engine.bias_weights),
        f"{outdir}/final_bias.png",
        "Sampling bias",
        "Overlap parameter M",
        "Bias",
        xlim=(min_M, max_M),
    )
    save_1d_plot(
        m_axis,
        np.exp(engine.bias_weights),
        f"{outdir}/final_bias_exp.png",
        "Exponentiated sampling bias",
        "Overlap parameter M",
        "Exp(Bias)",
        xlim=(min_M, max_M),
    )

print(f"Finished with {len(bias_history)} bias updates")
if not convergence_reached:
    print("Run ended without meeting the convergence checks.")

if convergence_reached:
    print(f"Saved bias plots in {outdir}")

print(f"Seed:{seed}")
