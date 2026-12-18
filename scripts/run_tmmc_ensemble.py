"""Run independent FCC/HCP replicas locally, then plot their mean and SEM."""

import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from hpmc.tmmc import TMMCConfig
from hpmc.tmmc_ensemble import average_runs, save_average


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2, help="Maximum simultaneous runs (default: 2)")
    args = parser.parse_args()
    try:
        config = TMMCConfig.from_json(args.config)
        if args.runs < 2 or args.workers < 1 or args.first_seed < 0 or args.first_seed + args.runs > 2**64:
            raise ValueError("Use at least two runs, positive workers and valid nonnegative seeds")
        if config.production.sweeps <= 0:
            raise ValueError("An ensemble needs positive production sweeps")
        base = args.outdir.resolve()
        seeds = list(range(args.first_seed, args.first_seed + args.runs))
        if (base / "manifest.json").exists() or any((base / f"seed_{seed}").exists() for seed in seeds):
            raise ValueError("This batch already has outputs; select a fresh --outdir")
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    base.mkdir(parents=True, exist_ok=True)
    logs = base / "logs"
    logs.mkdir(exist_ok=True)
    frozen_config = base / "config.json"
    frozen_config.write_text(json.dumps(asdict(config), indent=2) + "\n")
    workers = min(args.workers, len(seeds))
    manifest = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                "workers": workers, "runs": {str(seed): {"status": "queued"} for seed in seeds}}

    def save_manifest():
        temporary = base / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(base / "manifest.json")

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    save_manifest()
    environment = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[key] = "1"
    environment["MPLBACKEND"] = "Agg"
    environment["MPLCONFIGDIR"] = str(base / "matplotlib_cache")
    root = Path(__file__).resolve().parents[1]
    pending, active, failed = deque(seeds), {}, []
    print(f"Starting {len(seeds)} FCC/HCP runs, {workers} at a time; {config.production.sweeps:,} production sweeps per run", flush=True)
    print(f"Results: {base}", flush=True)
    try:
        while pending or active:
            while pending and len(active) < workers:
                seed = pending.popleft()
                log_path = logs / f"seed_{seed}.log"
                log = log_path.open("w")
                command = [sys.executable, "-u", str(root / "scripts/run_tmmc.py"),
                           "--config", str(frozen_config), "--outdir", str(base), "--seed", str(seed)]
                try:
                    process = subprocess.Popen(command, cwd=root, env=environment,
                                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                except BaseException:
                    log.close()
                    raise
                active[seed] = process, log, time.monotonic()
                manifest["runs"][str(seed)] = {"status": "running", "pid": process.pid, "log": str(log_path)}
                save_manifest()
                print(f"Started seed {seed} (PID {process.pid})", flush=True)
            for seed, (process, log, started) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                result = base / f"seed_{seed}/fcc_hcp_free_energy_results.npz"
                success = code == 0 and result.is_file()
                row = manifest["runs"][str(seed)]
                row.update(status="complete" if success else "failed", exit_code=code,
                           elapsed_seconds=time.monotonic() - started)
                if not success:
                    failed.append(seed)
                del active[seed]
                save_manifest()
                print(f"Seed {seed}: {row['status']} ({row['elapsed_seconds'] / 60:.1f} minutes)", flush=True)
            if active:
                time.sleep(2)
        if failed:
            raise RuntimeError(f"Seeds {failed} failed or did not reach production; see their logs. No ensemble average was made.")
        files = [base / f"seed_{seed}/fcc_hcp_free_energy_results.npz" for seed in seeds]
        summary = save_average(average_runs(files), base / "ensemble", error="sem",
                               ylim=(config.output.min_e, config.output.max_e),
                               benchmark=config.output.benchmark_e, benchmark_error=config.output.benchmark_error)
        manifest["status"] = "complete"
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save_manifest()
        print(f"Final mean: {summary['final_mean']:.6g} ± {summary['final_sem']:.4g} (SEM, plot units)", flush=True)
        print(f"Graph: {base / 'ensemble/entropy_mean.png'}", flush=True)
    except BaseException as error:
        for seed, (process, log, _) in active.items():
            process.terminate()
        for seed, (process, log, _) in active.items():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()
            manifest["runs"][str(seed)]["status"] = "interrupted"
        manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        manifest["error"] = str(error)
        save_manifest()
        raise


if __name__ == "__main__":
    main()
