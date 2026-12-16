# Final-Year-Physics-Project

## Setup Guide

### For developers

#### Setup

```bash
# Make sure you have brew installed
brew install cmake, llvm

# 1. Compile C++ libraries
# For mac users:
cmake --preset mac-llvm
# For linux users:
cmake -B build         # (-DCMAKE_BUILD_TYPES=Release for optimised mode)
# Then for all users:
cmake --build build -j # Run every time there is an update to the C++ code

# 2. Instantiate and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install required libraries
pip install -r requirements.txt
pip install -e .
```

#### Updating Python libraries

```bash
pip freeze --exclude-editable > requirements.txt
```

### Testing

```bash
pytest -s          # For Python tests
./build/hsmc_tests # For C++ GTests
```

### Benchmarking

```bash
python scripts/run_bench.py -n 216 -l 10.0 -s 10000
```

### Storing Jupyter Notebooks

#### Storing at markdown files

```bash
jupytext --to markdown [filepath]
```

#### Converting back to local .ipynb files

```bash
jupytext --to notebook [filepath]
```

### Simulations

#### 1. Running a single simulation

Run a single trajectory by specifying a configuration file, output directory, and RNG seed:

```bash
python run.py --config configs/fcc_hcp.json --outdir [outdir] --seed [seed]
```

Outputs and a copy of the resolved configuration are saved to `[outdir]/seed_[seed]/`.

#### 2. Running parallel simulation

##### Using GNU Parallel

Make sure you have GNU parallel installed:

```bash
mkdir -p [outdir]
seq 1 9 | parallel -j 8 "python -u scripts/run_sim.py --config [config] --outdir [outdir] --seed {} > [outdir]/seed_{}.log 2>&1"
```

* **`-j 8`**: Limits execution to 8 concurrent processes (one per CPU core).
* **`python -u`**: Flushes console output immediately so log files update in real time.
* **`> .../seed_{}.log 2>&1`**: Captures both standard output and any error tracebacks per replica.

##### Using Tmux

```bash
tmux new-session -d -s lsmc -n seed_1 "python scripts/run_sim.py --config [config] --outdir [outdir] --seed 1; read"
for s in {2..8}; do
    tmux new-window -t lsmc -n "seed_$s" "python scripts/run_sim.py --config [config] --outdir [outdir] --seed $s; read"
done
tmux attach -t lsmc
```

### Least-squares transition-matrix entropy measurement

Run TMMC using a JSON configuration, an output directory and a seed, like the
Wang–Landau runner:

```bash
.venv/bin/python -u scripts/run_tmmc.py \
  --config sim_configs/tmmc_fcc_hcp_6x6x6.json \
  --outdir results/tmmc \
  --seed 1
```

The example configuration uses FCC/HCP at reduced density 0.7778 with 216
particles and 50 million production sweeps. It separates `system`, `training`,
`production` and `output` settings. Training checks, macrostate bounds, movement
size, production length and plot limits can all be changed
without editing Python. Existing sweep flags can override the config, for example
`--production-sweeps 10000000`.

Outputs go into `results/tmmc/seed_1/`, including:

- `config.json`: the resolved settings and seed.
- `converged_bias.npz` and `tmmc_diagnostics.npz`: training outputs.
- `final_bias.png` and `final_bias_exp.png`: trained bias plots.
- `fcc_hcp_free_energy_results.npz` and `fcc_hcp_free_energy.png`: final data and plot.

Only the final entropy plot is saved; intermediate `convergence_sweep_*.png`
files are not produced. Sweep-by-sweep checkpoint histories remain in the final
NPZ file. The legacy `output.plot_interval` setting is accepted but ignored.
`production.bias_update_interval` sets measurement checkpoints and optional bias
updates.
`output.print_int` sets training batches between detailed logs. Plot limits
`output.min_e` and `output.max_e` apply to the upper panel; a lower panel shows the
full data range, including initial excursions. Both panels show only the entropy
estimate from the cumulative collection matrix. The production-only and visit
estimates and block diagnostics remain saved in the NPZ data. Set
`output.benchmark_e` to `null`
to remove the reference line.

The importable wrapper can also be used from Python:

```python
from hpmc.tmmc import TMMCConfig, run_tmmc

config = TMMCConfig.from_json("sim_configs/tmmc_fcc_hcp_6x6x6.json")
run_tmmc(seed=1, base_dir="results/tmmc", config=config)
```

The run trains using weighted least squares, then holds the bias fixed during
production by default. Training and production share the same engine, states,
RNG and cumulative collection matrix. The main entropy estimate includes all
training, equilibration and production counts. Production-only estimates,
reweighted fixed-bias visits, nonoverlapping blocks and round trips are saved as
diagnostics. The eigenvector solvers remain available in `hpmc.tmmc` but are not
used by the wrapper.

A block without a connected reciprocal-transition graph reports `NaN`, since its
relative phase weight is unmeasured. `block_standard_error` uses complete,
equal-length blocks and is available only when all those blocks yield estimates.
Compare longer blocks and separate seeds to assess correlation and drift; passing
the training checks alone does not establish entropy convergence.

Set `production.adapt_bias` to `true` (or use `--adapt-production-bias`) to update
the sampling bias at measurement checkpoints. The visit-based entropy cross-check
is disabled in that mode because its histogram spans different biases.

The previous command still works and keeps its `tmmc_seed_<seed>/` layout:

```bash
.venv/bin/python scripts/transition_matrix.py --seed 7 --production-sweeps 10000000
```

To replot a saved run with different limits:

```bash
.venv/bin/python scripts/replot_entropy.py \
  --results results/tmmc/seed_1/fcc_hcp_free_energy_results.npz --ylim 40 160
```

For the old output layout, `scripts/replot_entropy.py --seed 2952 --ylim 40 160`
continues to work.
