"""Compatibility entry point for the importable TMMC wrapper.

Numerical estimators, including the retained eigenvector methods, live in
hpmc.tmmc. Existing command-line options remain supported.
"""

from hpmc.tmmc import (  # re-export the numerical helpers used by earlier experiments
    TMMCConfig,
    calculate_bias,
    calculate_eigenvector_bias,
    calculate_eigenvector_candidates,
    calculate_high_precision_bias,
    calculate_transition_matrix,
    check_convergence,
    entropy_from_histogram,
    entropy_from_log_probabilities,
    main,
    measured_entropy,
    observe_round_trip,
    reciprocal_components,
    run_tmmc,
    save_eigenvector_plots,
)


if __name__ == "__main__":
    main()
