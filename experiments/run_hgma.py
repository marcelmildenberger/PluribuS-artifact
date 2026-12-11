#!/usr/bin/env python3
"""Hypergraph-based graph matching attack (H-GMA) on PluribuS or SAUL.

Each setting writes config.json and result.json in its own folder
(sbox_<b>_rounds_<r>/ or saul_k<k>/), and benchmark.tsv collects the finished
settings, in a timestamped folder under the results root.

    python experiments/run_hgma.py --scheme pluribus
    python experiments/run_hgma.py --scheme saul
"""

import numpy as np
import pandas as pd

from attack_common import (ATTACK_DATA, QID_COLUMNS, RECORD_ID_COLUMN, attack_settings, attack_workers, encode,
                           load_attack_records, parse_attack_arguments, setting_label)

GLOBAL_CONFIG = {
    "plain_data": ATTACK_DATA,
    "record_id": RECORD_ID_COLUMN,
    "quasi_identifiers": list(QID_COLUMNS),
    "population_records": 1000,
    "maximum_records": 1000,
    "overlap": 1.0,
    "workers": attack_workers(16),
    "seed": 42,
}

ATTACK_CONFIG = {
    "plaintext_tuple_threshold": 5,
    "encoded_tuple_multiplier": 1.1,
}

EMB_CONFIG = {
    "walk_length": 100,
    "walks_per_node": 20,
    "p": 250,
    "q": 300,
    "dimensions": 128,
    "context": 10,
    "epochs": 5,
    "verbose": True,
}

ALIGN_CONFIG = {
    "reg_ws": 0.33,
    "reg_init": 1,
    "batchsize": 1000,
    "learning_rate": 200.0,
    "wasserstein_iterations": 100,
    "initial_iterations": 5,
    "epochs": 100,
    "learning_rate_decay": 1,
    "sqrt": True,
    "early_stopping": 10,
    "verbose": True,
}


def main():
    args = parse_attack_arguments("hgma", __doc__)
    from hgma_job import run_job
    from pluribus_helpers.io_utils import atomic_output, read_json_checkpoint, sweep_run_directory, write_json_atomic

    plain, _ = load_attack_records()
    released_ids = np.asarray(plain.ids, dtype=str)
    run_dir = sweep_run_directory(args.output_dir)
    benchmark_path = run_dir / "benchmark.tsv"
    settings = attack_settings(args)
    results = {}
    for setting in settings:
        result = read_json_checkpoint(run_dir / setting_label(setting) / "result.json")
        if result.get("status") in ("complete", "no_edges") and all(
                result.get(key) == value for key, value in setting.items()):
            results[setting_label(setting)] = result

    def write_benchmark():
        rows = [results[setting_label(setting)] for setting in settings if setting_label(setting) in results]
        with atomic_output(benchmark_path) as temporary_path:
            pd.DataFrame(rows).to_csv(temporary_path, sep="\t", index=False)

    print(f"Writing benchmark results to {benchmark_path}", flush=True)
    if results:
        write_benchmark()

    plaintext_cache = {}
    for setting in settings:
        label = setting_label(setting)
        if label in results:
            continue
        print(f"H-GMA on {args.scheme} {setting}", flush=True)
        released = encode(args.scheme, args.key, setting, plain, GLOBAL_CONFIG["workers"])
        job_dir = run_dir / label
        encoding = ({"input_mode": "minhash", **setting} if args.scheme == "pluribus"
                    else {"scheme": "SAUL", "num_bits": released.shape[1], **setting})
        job = {**GLOBAL_CONFIG, **ATTACK_CONFIG, "encoding": {**encoding, "secret": args.key},
               "embedding": EMB_CONFIG.copy(), "alignment": ALIGN_CONFIG.copy(),
               "output_dir": str(job_dir), "num_bits": released.shape[1]}
        job_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(job_dir / "config.json", job)
        result = run_job(job, released=released, released_ids=released_ids, plaintext_cache=plaintext_cache)
        result = {**encoding, "seed": job["seed"], "num_bits": released.shape[1], **result}
        write_json_atomic(job_dir / "result.json", result)
        results[label] = result
        write_benchmark()


if __name__ == "__main__":
    main()
