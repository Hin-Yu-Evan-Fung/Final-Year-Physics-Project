import time

# Include imports, training, measurement and output saving in the total runtime.
script_start_time = time.perf_counter()

import argparse
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import random
from collections import deque
from decimal import Decimal, localcontext


import hpmc
from hpmc.utils.lattice import generate_lattice
from hpmc.sim import Sim, SimConfig
from hpmc.utils.plot import save_1d_plot

"""TMMC experiment with bias training followed by collection-matrix measurement.

Collect unbiased proposal counts while sampling with the current bias. The
default estimator uses weighted least squares throughout training. Eigenvector
mode uses least squares for exploration until the full range connects, then
solves the stationary eigenvector equation at eigenvalue 1 in high precision.
Until the graphs connect, their relative offsets and unsampled-bin weights
are exploration guesses, not measured equilibrium probabilities.
Still need to implement Wang-Landau into eigenvector method TMMC and then run on SCRTP to check speeds.
"""

# %% 1. Simulation settings (Standard result at density 0.7778)
parser = argparse.ArgumentParser(description="Train a TMMC bias, then estimate entropy from the cumulative collection matrix.")
parser.add_argument(
    "--bias-method", choices=("least_squares", "eigenvector"),
    default="least_squares", help="Estimator used after the full range connects.",
)
parser.add_argument("--seed", type=int, default=None, help="Optional fixed training seed.")
parser.add_argument("--production-sweeps", type=int, default=100_000_000, help="Measurement sweeps after training; 0 means train only.")
parser.add_argument("--equilibration-sweeps", type=int, default=10_000, help="Settling sweeps between training and measurement.")
parser.add_argument("--bias-update-interval", type=int, default=10_000, help="Measurement sweeps between bias updates.")
args = parser.parse_args()
if args.seed is not None and args.seed < 0:
    parser.error("--seed must be nonnegative")
if args.production_sweeps < 0 or args.equilibration_sweeps < 0 or args.bias_update_interval < 1:
    parser.error("Sweep budgets must be nonnegative and the bias-update interval positive")

radius = 0.5

# Matcheed the density conversion used in scripts/run_sim.py.
reduced_density = 0.7778
packing_fraction = (
    reduced_density
    * np.sqrt(2)
    * (4.0 / 3.0)
    * np.pi
    * radius**3
)

nx, ny, nz = 6, 6, 6

min_M, max_M = -130, 130

seed = random.randint(0,10000) if args.seed is None else args.seed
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

# %% Runs a collection bathc and returns corresponding collection matrix

def run_collection_batch() -> np.ndarray:
    engine.run_batch(
    sweeps=sweeps_per_batch,
    max_disp=max_disp,
    )

    return read_collection()


def read_collection() -> np.ndarray:
    """Read all accumulated counts without advancing or resetting the engine."""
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

    # Creates boolean matrix indicating whether a transition is connected.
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


def calculate_eigenvector_candidates(collection, min_pair_count=5):
    """Return the two modes nearest eigenvalue 1, including ambiguous modes."""
    counts = np.asarray(collection, dtype=np.float64)
    T = calculate_transition_matrix(counts)
    if np.any(counts.sum(axis=1) == 0):
        raise RuntimeError("Eigenvector calculation needs every row sampled")

    _, components = reciprocal_components(counts, min_pair_count)
    if len(counts) > 1 and (
        len(components) != 1 or len(components[0]) != len(counts)
    ):
        raise RuntimeError("Eigenvector calculation needs a connected full range")

    eigenvalues, eigenvectors = np.linalg.eig(T.T)
    if not np.all(np.isfinite(eigenvalues)) or not np.all(np.isfinite(eigenvectors)):
        raise RuntimeError("Eigensolver returned nonfinite results")

    order = np.argsort(np.abs(eigenvalues - 1.0), kind="stable")[:2] # Can change to collect more than the closest 2 eigenvalues
    values = eigenvalues[order]
    vectors = np.array(eigenvectors[:, order], dtype=np.complex128, copy=True)
    # Give each stored vector unit L1 norm and a reproducible overall phase.
    # These are eigenmodes, not necessarily positive probability distributions.
    vectors /= np.abs(vectors).sum(axis=0)
    for column in range(vectors.shape[1]):
        largest = vectors[np.argmax(np.abs(vectors[:, column])), column]
        vectors[:, column] *= np.conj(largest) / abs(largest)
    residuals = np.sum(np.abs(T.T @ vectors - vectors * values), axis=0)
    return {
        "eigenvalues": values,
        "eigenvectors": vectors,
        "distances_from_one": np.abs(values - 1.0),
        "residuals": residuals,
    }


def calculate_eigenvector_bias(collection, min_pair_count=5, candidates=None):
    """Use a resolved stationary mode; reject ambiguous or unreliable results.

    Optional candidates must come from this same collection matrix. Distances
    from 1 alone do not establish accuracy: also check positivity, precision
    and the stationary residual before taking logarithms.
    """
    T = calculate_transition_matrix(collection)
    if candidates is None:
        candidates = calculate_eigenvector_candidates(collection, min_pair_count)
    distances = candidates["distances_from_one"]
    if distances[0] > 1e-10:
        raise RuntimeError("No eigenvalue sufficiently close to 1")
    # Require a 100-fold distance separation above a roundoff-scale floor.
    # This is a conservative numerical check, not statistical uncertainty.
    roundoff_floor = (
        100 * np.finfo(float).eps * max(1.0, np.linalg.norm(T.T, ord=np.inf))
    )
    if len(distances) > 1 and distances[1] <= max(roundoff_floor, 100 * distances[0]):
        raise RuntimeError(
            "Two eigenvalues remain numerically indistinguishable near 1; "
            "keeping the previous bias and collecting more"
        )
    vector = candidates["eigenvectors"][:, 0]
    if np.max(np.abs(vector.imag)) > 1e-10:
        raise RuntimeError("Stationary eigenvector has a significant imaginary part")
    vector = vector.real
    total = vector.sum()
    if not np.isfinite(total) or abs(total) <= np.finfo(float).eps * np.abs(vector).sum():
        raise RuntimeError("Cannot normalize the stationary eigenvector")

    # Normalization also removes the eigenvector's arbitrary overall sign.
    probabilities = vector / total
    if np.any(probabilities <= 0):
        raise RuntimeError("Stationary probabilities are not strictly positive")
    precision_floor = 100 * np.finfo(float).eps * probabilities.max()
    if probabilities.min() <= precision_floor:
        raise RuntimeError(
            "Smallest stationary probabilities are too close to numerical precision "
            "for a reliable logarithm"
        )

    residual = float(np.linalg.norm(T.T @ probabilities - probabilities, ord=1))
    if not np.isfinite(residual) or residual > 1e-10:
        raise RuntimeError(f"Stationary eigenvector residual is too large: {residual:.3g}")

    eigen_bias = np.log(probabilities)
    eigen_bias -= eigen_bias.max()
    return eigen_bias, probabilities, candidates["eigenvalues"][0], residual


def _stationary_bias_at_precision(counts, digits):
    """Solve the eigenvector equation at the known eigenvalue 1 in Decimal."""
    with localcontext() as context:
        context.prec = digits
        zero, one = Decimal(0), Decimal(1)
        size = len(counts)
        matrix = [[zero] * size for _ in range(size)]
        rates = []

        # Build (T - I).T directly from counts at this precision. Constructing
        # each diagonal as minus the outgoing rates avoids subtracting nearly
        # equal numbers in T[i,i] - 1 and preserves probability conservation.
        for i in range(size):
            row = [Decimal(str(value)) for value in counts[i]]
            total = sum(row, zero)
            outgoing = zero
            for j in np.flatnonzero(counts[i]):
                if i == j:
                    continue
                rate = row[j] / total
                matrix[j][i] = rate
                outgoing += rate
                rates.append((i, j, rate))
            matrix[i][i] = -outgoing

        # One balance equation is redundant. Replace it by sum(P) = 1.
        matrix[-1] = [one] * size
        rhs = [zero] * (size - 1) + [one]
        # For a connected Markov chain, the leading principal blocks of the
        # balance matrix are nonsingular. Skip zeros to exploit small M jumps.
        for k in range(size - 1):
            pivot = matrix[k][k]
            if pivot == zero:
                raise RuntimeError(f"Zero stationary-system pivot at {digits} digits")
            columns = [j for j in range(k + 1, size) if matrix[k][j] != zero]
            for i in range(k + 1, size):
                if matrix[i][k] == zero:
                    continue
                factor = matrix[i][k] / pivot
                matrix[i][k] = zero
                for j in columns:
                    matrix[i][j] -= factor * matrix[k][j]
                rhs[i] -= factor * rhs[k]

        probabilities = [zero] * size
        for i in reversed(range(size)):
            if matrix[i][i] == zero:
                raise RuntimeError(f"Singular stationary system at {digits} digits")
            tail = sum(
                (matrix[i][j] * probabilities[j] for j in range(i + 1, size)
                 if matrix[i][j] != zero), zero,
            )
            probabilities[i] = (rhs[i] - tail) / matrix[i][i]
        if any(not p.is_finite() or p <= zero for p in probabilities):
            raise RuntimeError(f"Invalid stationary probabilities at {digits} digits")
        total = sum(probabilities, zero)
        probabilities = [p / total for p in probabilities]

        # Check every original balance equation, including the replaced row.
        # Scaling by P[i] prevents tiny-probability bins from hiding errors.
        balance = [zero] * size
        for i, j, rate in rates:
            flow = probabilities[i] * rate
            balance[i] -= flow
            balance[j] += flow
        relative_residual = max(abs(value) / p for value, p in zip(balance, probabilities))
        if relative_residual > Decimal("1e-20"):
            raise RuntimeError(f"Stationary balance is unresolved at {digits} digits")

        logs = [p.ln() for p in probabilities]
        maximum = max(logs)
        # Take logarithms BEFORE conversion to float, preserving tiny weights.
        bias = np.array([float(value - maximum) for value in logs])
        if not np.all(np.isfinite(bias)):
            raise RuntimeError("High-precision logarithmic bias is nonfinite")
        return {
            "bias": bias,
            "probabilities": np.array([float(p) for p in probabilities]),
            "probability_strings": np.array([str(p) for p in probabilities]),
            "digits": digits,
            "relative_residual": float(relative_residual),
            "residual": float(sum((abs(value) for value in balance), zero)),
        }


def calculate_high_precision_bias(
    collection, min_pair_count=5, precisions=(50, 80, 110), bias_tolerance=1e-8,
):
    """Accept a stationary eigenvector only after agreement across precisions.

    This tests numerical accuracy for the supplied counts, not statistical
    convergence of those counts. No eigenvalue separation is required.
    """
    counts = np.asarray(collection, dtype=np.float64)
    calculate_transition_matrix(counts)
    if np.any(counts.sum(axis=1) == 0):
        raise RuntimeError("High-precision calculation needs every row sampled")
    _, components = reciprocal_components(counts, min_pair_count)
    if len(counts) > 1 and (
        len(components) != 1 or len(components[0]) != len(counts)
    ):
        raise RuntimeError("High-precision calculation needs a connected full range")
    if (
        len(precisions) < 2 or any(d < 30 for d in precisions)
        or any(a >= b for a, b in zip(precisions, precisions[1:]))
        or not np.isfinite(bias_tolerance) or bias_tolerance <= 0
    ):
        raise ValueError("Use increasing precisions >= 30 and a positive bias tolerance")

    previous = None
    failures = []
    for digits in precisions:
        try:
            current = _stationary_bias_at_precision(counts, digits)
        except RuntimeError as error:
            failures.append(str(error))
            previous = None
            continue
        if previous is not None:
            # Compare bias differences, eliminating any arbitrary constant.
            difference = float(np.max(np.abs(
                (current["bias"] - current["bias"][0])
                - (previous["bias"] - previous["bias"][0])
            )))
            if difference <= bias_tolerance:
                current["previous_digits"] = previous["digits"]
                current["precision_bias_difference"] = difference
                return current
            failures.append(f"Bias changes by {difference:.3g} at {digits} digits")
        previous = current
    raise RuntimeError(
        "Stationary bias did not stabilize across precisions; " + "; ".join(failures)
    )


def save_eigenvector_plots(history, macrostates, outdir, applied_bias):
    """Save training diagnostics, even when neither candidate can be applied."""
    batches = np.array([entry[0] for entry in history])
    distances = np.stack([entry[1]["distances_from_one"] for entry in history])
    latest = history[-1][1]

    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    for column in range(distances.shape[1]):
        ax.plot(batches, distances[:, column], label=f"Candidate {column + 1}")
    # Unlike a log scale, symlog also displays distances rounded to exactly 0.
    ax.set_yscale("symlog", linthresh=np.finfo(float).eps)
    ax.set_xlabel("Batch")
    ax.set_ylabel(r"$|\lambda - 1|$")
    ax.set_title("Eigenvalues ranked by distance from 1 at each checkpoint")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{outdir}/eigenvalue_distances.png", dpi=150)

    fig = Figure(figsize=(8, 6))
    axes = fig.subplots(2, 1, sharex=True)
    for column in range(latest["eigenvectors"].shape[1]):
        vector = latest["eigenvectors"][:, column]
        axes[0].plot(macrostates, vector.real, label=f"Candidate {column + 1}")
        axes[1].plot(macrostates, vector.imag, label=f"Candidate {column + 1}")
    axes[0].set_title(f"Candidate eigenvectors at batch {batches[-1]} (unit L1 norm)")
    axes[0].set_ylabel("Real component")
    axes[1].set_ylabel("Imaginary component")
    axes[1].set_xlabel("Macrostate M")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{outdir}/eigenvector_candidates.png", dpi=150)

    save_1d_plot(
        macrostates, applied_bias, f"{outdir}/current_applied_bias.png",
        "Current applied bias (training diagnostic)", "Macrostate M", "Bias",
        grid=True,
    )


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
    min_recent_attempts=20,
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
max_batches = 20000
bias_updates = 0
learned = np.zeros(n_bins, dtype=bool)

# Initial diagnostic settings; agreement across independent runs is still needed.
convergence_window = 100
bias_tolerance = 0.03 # Natural-log units relative to M = 0.
min_recent_attempts = 50
min_recent_round_trips = 3
convergence_history = deque(maxlen=convergence_window + 1)
reference_index = -min_M
left_threshold = min_M + 0.1 * (max_M - min_M)
right_threshold = max_M - 0.1 * (max_M - min_M)
trip_anchor = None
trip_crossed = False
round_trips = 0
convergence_reached = False
bias_method = "weighted least squares"
eigenvector_checkpoint_saved = False
solver_metadata = {}

# Sim manages progress and output; the loop below still controls every move
# and bias update. Free-energy measurement is disabled during bias training.
cfg = SimConfig(sweeps_per_batch=sweeps_per_batch, batches=max_batches)
outdir = (
    f"tmmc_eigenvector_seed_{seed}" if args.bias_method == "eigenvector"
    else f"tmmc_seed_{seed}"
)
bias_file = (
    f"{outdir}/converged_bias.npz" if args.bias_method == "eigenvector"
    else "converged_bias.npz"
)
diagnostics_file = (
    f"{outdir}/tmmc_diagnostics.npz" if args.bias_method == "eigenvector"
    else "tmmc_diagnostics.npz"
)
print(f"Requested bias method: {args.bias_method}; seed: {seed}")
with Sim(
    engine, cfg, outdir=outdir,
    measure_free_energy=False, save_bias_plots=False,
) as sim:
    for batch in range(1, max_batches + 1):
        # Continue from the current states using the current bias.
        collection = run_collection_batch()
        sim.record_batch(reference_index, n_particles)
        sim.update_log(batch)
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
            diagnostics_file,
            collection=collection,
            bias=np.array(engine.bias_weights, copy=True),
            macrostates=macrostates,
            batch=batch,
            current_M=engine.M,
            seed=seed,
            requested_bias_method=args.bias_method,
            applied_bias_method=bias_method,
        )
        _, components = reciprocal_components(collection)
        fully_connected = len(components) == 1 and len(components[0]) == n_bins
        try:
            if args.bias_method == "eigenvector" and fully_connected:
                stationary = calculate_high_precision_bias(collection)
                bias = stationary["bias"]
                estimated = np.ones(n_bins, dtype=bool)
                learned |= estimated
                bias_method = "stationary eigenvector"
                solver_metadata = {
                    "eigenvalue": 1.0,
                    "eigenvector_digits": stationary["digits"],
                    "previous_digits": stationary["previous_digits"],
                    "precision_bias_difference": stationary["precision_bias_difference"],
                    "relative_balance_residual": stationary["relative_residual"],
                }
                if batch % 100 == 0 or not eigenvector_checkpoint_saved:
                    np.savez_compressed(
                        f"{outdir}/high_precision_bias.npz",
                        batch=batch, seed=seed, macrostates=macrostates,
                        collection=collection, eigenvalue=1.0, **stationary,
                    )
                    eigenvector_checkpoint_saved = True
                print(
                    "Stationary eigenvector at known eigenvalue 1: "
                    f"{stationary['previous_digits']} vs {stationary['digits']} digits, "
                    f"bias difference = {stationary['precision_bias_difference']:.3g}, "
                    f"relative residual = {stationary['relative_residual']:.3g}"
                )
            else:
                bias, estimated, learned = calculate_bias(
                    collection,
                    previous_bias=engine.bias_weights,
                    previously_estimated=learned,
                )
                bias_method = (
                    "least-squares exploration" if args.bias_method == "eigenvector"
                    else "weighted least squares"
                )
                solver_metadata = {}
        except (RuntimeError, np.linalg.LinAlgError) as error:
            # Keep the previous weights and continue collecting.
            print(f"Bias unchanged: {error}")
            convergence_history.clear()
            continue

        engine.set_bias_weights(bias)
        bias_updates += 1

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

        print(f"Applied bias update {bias_updates} ({bias_method})")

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
            print("Training stopping criteria met; saving bias before measurement.")
            np.savez_compressed(
            bias_file,
            bias_weights=np.array(engine.bias_weights, copy=True),
            collection=collection,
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
            bias_method=bias_method,
            requested_bias_method=args.bias_method,
            **solver_metadata,
            )
            print(f"Saved {bias_file}")
            sim.save_bias_plots = True
            break

print(f"Training finished with {bias_updates} bias updates")
if not convergence_reached:
    print("Run ended without meeting the convergence checks.")

if convergence_reached:
    print(f"Saved bias plots in {outdir}")


# %% Collection-matrix entropy: retain the engine, RNG, states and all counts.
def entropy_from_log_probabilities(log_probabilities, min_M, n_particles):
    """Return (S_HCP - S_FCC)/(N k_B) from the estimated unbiased log p(M).

    Entries start at min_M. An arbitrary constant offset is allowed. For our
    symmetric switch rule, the M=0 gateway has equal equilibrium phase weights.
    """
    log_p = np.asarray(log_probabilities, dtype=np.float64)
    if log_p.ndim != 1 or not np.all(np.isfinite(log_p)):
        raise ValueError("Log probabilities must be a finite 1D array")
    if isinstance(min_M, bool) or not isinstance(min_M, (int, np.integer)):
        raise ValueError("min_M must be an integer")
    if (isinstance(n_particles, bool)
            or not isinstance(n_particles, (int, np.integer)) or n_particles <= 0):
        raise ValueError("n_particles must be a positive integer")
    zero_index = -min_M
    if not 0 < zero_index < len(log_p) - 1:
        raise ValueError("The range must contain negative M, zero and positive M")
    log_half_gateway = log_p[zero_index] - np.log(2.0)
    log_P_fcc = np.logaddexp(np.logaddexp.reduce(log_p[:zero_index]), log_half_gateway)
    log_P_hcp = np.logaddexp(np.logaddexp.reduce(log_p[zero_index + 1:]), log_half_gateway)
    return (log_P_hcp - log_P_fcc) / n_particles


if convergence_reached and args.production_sweeps > 0:
    print("Starting cumulative collection-matrix measurement with the same engine")
    training_collection = read_collection()
    training_sweeps = batch * sweeps_per_batch
    engine.run_batch(sweeps=args.equilibration_sweeps, max_disp=max_disp)

    # Visits are diagnostics only. Entropy is estimated from accumulated unbiased
    # transition counts, so it does not require the history of sampling biases.
    histogram = np.zeros((2, n_bins), dtype=np.int64)
    sampled_sweeps, delta_s_history = [], []
    bias_update_sweeps, applied_bias_methods = [], []
    phase_changes, previous_phase = 0, None
    bias = np.array(engine.bias_weights, copy=True)

    for sweep in range(1, args.production_sweeps + 1):
        engine.run_batch(sweeps=1, max_disp=max_disp)
        phase = 0 if engine.active_lattice == hpmc.LatticeType.A else 1
        index = engine.M - min_M
        histogram[phase, index] += 1
        if previous_phase is not None and phase != previous_phase:
            phase_changes += 1
        previous_phase = phase

        # Fit once for both entropy and bias updates, including a final estimate
        # from the complete collection matrix even when no further moves remain.
        if sweep % args.bias_update_interval == 0 or sweep == args.production_sweeps:
            collection = read_collection()
            expected_attempts = (training_sweeps + args.equilibration_sweeps + sweep) * n_particles
            test_collection_matrix(collection, expected_attempts)
            estimate = np.nan
            log_probabilities = np.full(n_bins, np.nan)
            probability_method = "unavailable"
            try:
                # Reuse the original training solvers, including eigenvector mode.
                if args.bias_method == "eigenvector":
                    stationary = calculate_high_precision_bias(collection)
                    new_bias = stationary["bias"]
                    applied_method = "stationary eigenvector"
                else:
                    new_bias, _, learned = calculate_bias(collection, bias, learned)
                    applied_method = "weighted least squares"
            except (RuntimeError, np.linalg.LinAlgError) as error:
                print(f"Measurement sweep {sweep}: entropy unavailable; bias unchanged: {error}")
            else:
                # Both solvers estimate log p(M), up to a constant. These are
                # inferred probabilities, not weights for reweighting visits.
                log_probabilities = new_bias - np.logaddexp.reduce(new_bias)
                probability_method = applied_method
                estimate = entropy_from_log_probabilities(log_probabilities, min_M, n_particles)
                if sweep < args.production_sweeps:
                    engine.set_bias_weights(new_bias)
                    bias = new_bias
                    bias_update_sweeps.append(sweep)
                    applied_bias_methods.append(applied_method)
                    print(f"Measurement sweep {sweep}: updated bias ({applied_method}); collection retained")
            sampled_sweeps.append(sweep)
            delta_s_history.append(estimate)

        if sweep % 10_000 == 0:
            print(f"Measurement {sweep}/{args.production_sweeps}: FCC={histogram[0].sum()}, HCP={histogram[1].sum()}, phase changes={phase_changes}")

    collection = read_collection()
    expected_attempts = (training_sweeps + args.equilibration_sweeps + args.production_sweeps) * n_particles
    test_collection_matrix(collection, expected_attempts)
    assert np.all(collection >= training_collection)
    assert histogram.sum() == args.production_sweeps
    np.testing.assert_array_equal(engine.bias_weights, bias)
    delta_s_over_kB = delta_s_history[-1]
    delta_S_over_kB = n_particles * delta_s_over_kB
    results_file = f"{outdir}/fcc_hcp_free_energy_results.npz"
    np.savez_compressed(
        results_file, histogram=histogram, collection=collection,
        log_probabilities=log_probabilities, probability_method=probability_method,
        entropy_estimator="cumulative collection matrix",
        bias_weights=bias, bias_update_interval=args.bias_update_interval,
        bias_update_sweeps=np.asarray(bias_update_sweeps),
        applied_bias_methods=np.asarray(applied_bias_methods, dtype=str),
        requested_bias_method=args.bias_method, min_M=min_M, max_M=max_M,
        packing_fraction=packing_fraction, radius=radius, nx=nx, ny=ny, nz=nz,
        lattice_a="fcc", lattice_b="hcp", n_particles=n_particles, seed=seed,
        training_sweeps=training_sweeps, equilibration_sweeps=args.equilibration_sweeps,
        production_sweeps=args.production_sweeps, observed_phase_changes=phase_changes,
        delta_S_over_kB=delta_S_over_kB, delta_s_over_kB=delta_s_over_kB,
        sampled_sweeps=np.asarray(sampled_sweeps), delta_s_history=np.asarray(delta_s_history),
    )
    print(f"Saved {results_file}; ΔS_HCP−FCC/(N k_B) = {delta_s_over_kB:.8g}")
    if not np.isfinite(delta_s_over_kB):
        print("Entropy unavailable: the final collection-matrix fit did not succeed")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sampled_sweeps, -1e5 * np.asarray(delta_s_history), label="Cumulative collection-matrix estimate")
    ax.axhline(133, color="black", linestyle="--", label="Published reference: 133 ± 3")
    ax.axhspan(130, 136, color="grey", alpha=0.2)
    ax.set_xlabel("Production sweeps (after equilibration)")
    ax.set_ylabel(r"$10^5(S_{\mathrm{FCC}}-S_{\mathrm{HCP}})/(N k_B)$")
    ax.set_title("Running FCC–HCP entropy difference")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{outdir}/fcc_hcp_free_energy.png", dpi=150)
    plt.close(fig)

print(f"Seed:{seed}")
elapsed_seconds = time.perf_counter() - script_start_time
hours, remainder = divmod(int(elapsed_seconds), 3600)
minutes, seconds = divmod(remainder, 60)
print(
    f"Total script runtime: {hours:02d}:{minutes:02d}:{seconds:02d} "
    f"(HH:MM:SS; {elapsed_seconds:.2f} seconds)"
)
