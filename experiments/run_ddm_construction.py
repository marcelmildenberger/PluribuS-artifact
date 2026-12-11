#!/usr/bin/env python3
"""Time the construction of one-round DDMs for every S-box width from 2 to 9 that divides N.

Three series:

* minhash-fourier:   MinHash input (N = 1,080), Fourier inversion
* minhash-recursion: MinHash input (N = 1,080), layered recursion
* onehot-fourier:    one-hot input (N = 2,592), Fourier inversion

Width 2 is a coordinate permutation, so both methods return the identity.
Every trial runs in a fresh worker process; the time excludes JIT warm-up and
the validation and export of the DDM. Results go to <output-dir>/results.csv
(one row per trial) and the DDMs to <output-dir>/kernels/. Rerunning with the
same --output-dir retries only missing or failed trials.

    python experiments/run_ddm_construction.py --threads 16
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pluribus_helpers.config import PluribuSConfig  # noqa: E402
from pluribus_helpers.io_utils import atomic_output, read_json_checkpoint, write_json_atomic  # noqa: E402

SERIES = {
    "minhash-fourier": ("minhash", "fourier"),
    "minhash-recursion": ("minhash", "recursion"),
    "onehot-fourier": ("onehot", "fourier"),
}
MAX_WIDTH = 9
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")
RESULT_FIELDS = ("series", "input_mode", "num_bits", "width", "method", "backend", "threads", "status",
                 "solve_seconds", "jit_warmup_seconds", "wall_seconds", "returncode",
                 "max_row_mass_error", "max_fourier_row_l1_error")


def solve_worker(output, num_bits, width, method, threads, tolerance):
    """Build one DDM in this (fresh) process and report its construction time as JSON."""
    from pluribus_helpers.ddm import weight_pair_output_pmf

    warmup = constructor = None
    if method == "fourier":
        from pluribus_helpers.ddm import balanced_ps_kernel

        constructor = partial(balanced_ps_kernel, num_bits, width, tolerance=tolerance, cache_dir=None)
    elif width >= 3:
        from pluribus_helpers import ddm_recursion

        constructor = partial(ddm_recursion.balanced_ps_kernel, num_bits, width, threads=threads)
        warmup = partial(ddm_recursion.warmup, width, threads=threads)

    warmup_seconds = 0.0
    if warmup is not None:
        started = perf_counter()
        warmup()
        warmup_seconds = perf_counter() - started
        weight_pair_output_pmf.cache_clear()  # Time the local laws inside the construction, as for Fourier.

    started = perf_counter()
    if constructor is None:
        axis = np.arange(0, num_bits + 1, 2)
        kernel = np.eye(len(axis))
        diagnostics = {"version": "identity"}
    else:
        result = constructor()
        axis, kernel, diagnostics = result["hd_axis"], result["kernel"], result["diagnostics"]
    seconds = perf_counter() - started

    row_mass = kernel.sum(axis=1)
    if (kernel.shape != (len(axis), len(axis)) or not np.isfinite(kernel).all() or np.any(kernel < 0)
            or not np.allclose(row_mass, 1, atol=1e-10, rtol=0)):
        raise ArithmeticError("Invalid DDM")
    with atomic_output(Path(output)) as temporary:
        np.savez_compressed(temporary, hd_axis=axis, kernel=kernel, diagnostics=json.dumps(diagnostics))
    print(json.dumps(dict(backend=diagnostics["version"], solve_seconds=seconds, jit_warmup_seconds=warmup_seconds,
                          max_row_mass_error=float(np.abs(row_mass - 1).max()))), flush=True)


def run_trial(directory, series, num_bits, width, threads, tolerance, environment):
    mode, method = SERIES[series]
    stem = f"{series}_k{width}"
    output = directory / "kernels" / f"{stem}.npz"
    request = dict(output=str(output), num_bits=num_bits, width=width, method=method, threads=threads,
                   tolerance=tolerance)
    row = dict(series=series, input_mode=mode, num_bits=num_bits, width=width, method=method, threads=threads,
               status="failed")
    started = perf_counter()
    with (directory / "logs" / f"{stem}.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"],
                                   input=json.dumps(request), text=True, stdout=subprocess.PIPE, stderr=log,
                                   env=environment)
        row["returncode"] = completed.returncode
        log.write(completed.stdout)
        if completed.returncode == 0 and output.is_file():
            row.update(json.loads(completed.stdout), status="ok")
    row["wall_seconds"] = perf_counter() - started
    return row


def record_agreement(directory, results, width):
    """Largest row-L1 difference between the recursion and the Fourier DDM at one width."""
    recursion = results.get(("minhash-recursion", width), {})
    fourier = results.get(("minhash-fourier", width), {})
    if recursion.get("status") == fourier.get("status") == "ok":
        with (np.load(directory / "kernels" / f"minhash-recursion_k{width}.npz") as left,
              np.load(directory / "kernels" / f"minhash-fourier_k{width}.npz") as right):
            recursion["max_fourier_row_l1_error"] = float(np.abs(left["kernel"] - right["kernel"]).sum(axis=1).max())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--series", choices=("all", *SERIES), nargs="+", default=["all"])
    parser.add_argument("--widths", type=int, nargs="+", help="a subset of the feasible widths")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU threads (default: all)")
    parser.add_argument("--tolerance", type=float, default=1e-10, help="Fourier row-L1 truncation budget")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/ddm_construction")
    args = parser.parse_args(argv)
    if args.worker:
        solve_worker(**json.load(sys.stdin))
        return 0

    lengths = {"minhash": PluribuSConfig(input_mode="minhash").output_num_bits,
               "onehot": PluribuSConfig(input_mode="incidence").output_num_bits}
    feasible = {mode: [k for k in range(2, MAX_WIDTH + 1) if n % k == 0] for mode, n in lengths.items()}
    selected = [series for series in SERIES if "all" in args.series or series in args.series]
    # MinHash first; within a mode, ascending width in the series order above.
    trials = [(series, width) for mode in ("minhash", "onehot") for width in feasible[mode]
              for series in selected if SERIES[series][0] == mode and (not args.widths or width in args.widths)]

    directory = args.output_dir.resolve()
    settings = dict(num_bits=lengths, feasible_widths=feasible, rounds=1, threads=args.threads,
                    tolerance=args.tolerance, python=sys.version.split()[0], numpy=np.__version__)
    saved = read_json_checkpoint(directory / "configuration.json")
    if saved and saved != settings:
        parser.error(f"{directory} holds a run with other settings; choose another --output-dir")
    for subdirectory in ("kernels", "logs"):
        (directory / subdirectory).mkdir(parents=True, exist_ok=True)
    write_json_atomic(directory / "configuration.json", settings)
    results_path = directory / "results.csv"
    results = {}
    if results_path.is_file():
        with results_path.open(encoding="utf-8", newline="") as handle:
            results = {(row["series"], int(row["width"])): row for row in csv.DictReader(handle)}

    environment = {**os.environ, **dict.fromkeys(THREAD_VARIABLES, str(args.threads))}
    for series, width in trials:
        if (results.get((series, width), {}).get("status") == "ok"
                and (directory / "kernels" / f"{series}_k{width}.npz").is_file()):
            continue
        mode = SERIES[series][0]
        print(f"{series} · N={lengths[mode]} · b={width}", flush=True)
        row = run_trial(directory, series, lengths[mode], width, args.threads, args.tolerance, environment)
        results[series, width] = row
        if mode == "minhash":
            record_agreement(directory, results, width)
        with atomic_output(results_path) as temporary, temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results.values())
        if row["status"] == "ok":
            print(f"  {float(row['solve_seconds']):.3f} s", flush=True)
        else:
            print(f"  failed (return code {row.get('returncode')}); see logs/{series}_k{width}.log", flush=True)

    print(f"Results written to {results_path}", flush=True)
    return int(any(results[key]["status"] != "ok" for key in trials))


if __name__ == "__main__":
    raise SystemExit(main())
