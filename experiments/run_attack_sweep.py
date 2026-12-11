#!/usr/bin/env python3
"""Run GMA, H-GMA and NEPAL against PluribuS and/or SAUL for several reproducible keys.

Results go to outputs/<scheme>_key_sweep/seed_<seed>/key_<index>/<attack>/run_*/
with metadata.json, execution.log and the runner's results/ folder. A finished
attack is skipped; an interrupted or failed one resumes in its newest run.
NEPAL starts only after every GMA and H-GMA run of the scheme succeeded.

    python experiments/run_attack_sweep.py                    # both schemes, 5 keys
    python experiments/run_attack_sweep.py --scheme saul --attack gma --key-index 0
"""

import argparse
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pluribus_helpers.io_utils import read_json_checkpoint, write_json_atomic  # noqa: E402

SCHEMES = {"pluribus": "PluribuS", "saul": "SAUL"}
ATTACKS = {"gma": "run_gma.py", "hgma": "run_hgma.py", "nepal": "run_nepal.py"}
NUM_KEYS = 5
MASTER_SEED = 42


def generate_key(scheme: str, master_seed: int, key_index: int) -> str:
    """Reproducible key of one sweep entry."""
    return hashlib.sha256(f"{scheme}:key:{master_seed}:{key_index}".encode()).hexdigest()


def run_attack(scheme, attack, key_index, key, master_seed, output_root):
    attack_dir = output_root / f"{scheme}_key_sweep" / f"seed_{master_seed}" / f"key_{key_index:03d}" / attack
    attack_dir.mkdir(parents=True, exist_ok=True)
    with (attack_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run_attempt(scheme, attack, key_index, key, master_seed, attack_dir, lock.fileno())


def _run_attempt(scheme, attack, key_index, key, master_seed, attack_dir, lock_fd):
    identity = {"scheme": SCHEMES[scheme], "attack": attack, "key_index": key_index, "key": key,
                "master_seed": master_seed}
    label = f"{SCHEMES[scheme]} {attack.upper()} | key {key_index:03d}"
    run_dir = None
    previous_runs = sorted((path for path in attack_dir.glob("run_*") if path.is_dir()),
                           key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in previous_runs:
        previous = read_json_checkpoint(path / "metadata.json")
        if any(previous.get(field) != value for field, value in identity.items()):
            continue
        if previous.get("status") == "finished" and previous.get("return_code") == 0:
            print(f"[SKIPPED] {label} | already finished", flush=True)
            return 0
        if run_dir is None:
            run_dir = path

    resumed = run_dir is not None
    if run_dir is None:
        run_dir = Path(mkdtemp(prefix="run_", dir=attack_dir))
    metadata_path = run_dir / "metadata.json"
    write_json_atomic(metadata_path, {**identity, "status": "running", "resumed": resumed})
    print(f"[{'RESUME' if resumed else 'START'}] {label}", flush=True)

    command = [sys.executable, "-u", str(ROOT / "experiments" / ATTACKS[attack]), "--scheme", scheme,
               "--key", key, "--output-dir", str(run_dir / "results"), "--resume"]
    started = time.perf_counter()
    try:
        with (run_dir / "execution.log").open("a") as log:
            # The child inherits the lock, so it stays held if this driver exits first.
            return_code = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                         stdout=log, stderr=subprocess.STDOUT, check=False,
                                         pass_fds=(lock_fd,)).returncode
    except KeyboardInterrupt:
        return_code = 130
    status = "finished" if return_code == 0 else "failed"
    if return_code in (130, -signal.SIGINT):
        status, return_code = "interrupted", 130
    elapsed = time.perf_counter() - started
    write_json_atomic(metadata_path, {**identity, "status": status, "resumed": resumed,
                                      "return_code": return_code, "runtime_seconds": elapsed})
    print(f"[{status.upper()}] {label} | {elapsed:.0f}s", flush=True)
    return return_code


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scheme", choices=("all", *SCHEMES), default="all")
    parser.add_argument("--attack", choices=("all", *ATTACKS), default="all")
    parser.add_argument("--keys", type=int, default=NUM_KEYS, help="number of keys (default: %(default)s)")
    parser.add_argument("--key-index", type=int, help="run only this key")
    parser.add_argument("--seed", type=int, default=MASTER_SEED, help="master seed of the keys")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs", help="results root (default: outputs/)")
    parser.add_argument("--dry-run", action="store_true", help="list the runs without starting them")
    args = parser.parse_args()
    if args.keys < 1 or (args.key_index is not None and not 0 <= args.key_index < args.keys):
        parser.error("--keys must be positive and --key-index must lie in [0, --keys)")

    schemes = list(SCHEMES) if args.scheme == "all" else [args.scheme]
    attacks = list(ATTACKS) if args.attack == "all" else [args.attack]
    key_indices = range(args.keys) if args.key_index is None else [args.key_index]
    any_failed = False
    for scheme in schemes:
        failed = False
        for attack in attacks:
            if attack == "nepal" and failed:
                print(f"[DEFERRED] {SCHEMES[scheme]} NEPAL | finish GMA and H-GMA first", flush=True)
                break
            for key_index in key_indices:
                key = generate_key(scheme, args.seed, key_index)
                if args.dry_run:
                    print(f"{SCHEMES[scheme]} {attack.upper()} | key {key_index:03d} | {key}")
                    continue
                return_code = run_attack(scheme, attack, key_index, key, args.seed, args.output_dir.resolve())
                if return_code == 130:
                    return 130
                failed |= return_code != 0
        any_failed |= failed
    return int(any_failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
