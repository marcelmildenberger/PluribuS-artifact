#!/usr/bin/env python3
"""Graph matching attack (GMA) on PluribuS or SAUL, using the graphMatching submodule.

Alice's records are encoded with the attacked scheme, Eve holds the plaintext
records (bigram Dice). Every setting of the sweep appends one row to
benchmark.tsv in a timestamped folder under the results root.

    python experiments/run_gma.py --scheme pluribus
    python experiments/run_gma.py --scheme saul --hash-counts 4 6
"""

import csv
import io

from attack_common import ATTACK_DATA, attack_settings, parse_attack_arguments

GLOBAL_CONFIG = {
    "Data": ATTACK_DATA,
    "Overlap": 1,
    "DropFrom": "Alice",
    "DevMode": False,
    "BenchMode": True,
    "Verbose": True,
    "MatchingMetric": "cosine",
    "Matching": "MinWeight",
    "Workers": -1,
    "SaveAliceEncs": False,
    "SaveEveEncs": False,
}

ENC_CONFIGS = {
    "pluribus": {
        "AliceAlgo": "PluribuS",
        "AliceSecret": None,
        "AliceN": 2,
        "AliceMetric": "hamming_distance",
        "EveAlgo": None,
        "EveSecret": "ATotallyDifferentString42",
        "EveN": 2,
        "EveMetric": "dice",
        "input_mode": "minhash",
        "sbox_width": 3,
        "rounds": 1,
    },
    "saul": {
        "AliceAlgo": "SAUL",
        "AliceSecret": None,
        "AliceN": 2,
        "AliceMetric": "dice",
        "EveAlgo": None,
        "EveSecret": "ATotallyDifferentString42",
        "EveN": 2,
        "EveMetric": "dice",
        "SAULLength": 1024,
        "SAULNumHash": 4,
    },
}

EMB_CONFIG = {
    "Algo": "Node2Vec",
    "AliceQuantile": 0.9,
    "AliceDiscretize": False,
    "AliceDim": 128,
    "AliceContext": 10,
    "AliceNegative": 1,
    "AliceNormalize": True,
    "EveQuantile": 0.9,
    "EveDiscretize": False,
    "EveDim": 128,
    "EveContext": 10,
    "EveNegative": 1,
    "EveNormalize": True,
    "AliceWalkLen": 100,
    "AliceNWalks": 20,
    "AliceP": 250,
    "AliceQ": 300,
    "AliceEpochs": 5,
    "AliceSeed": 42,
    "EveWalkLen": 100,
    "EveNWalks": 20,
    "EveP": 250,
    "EveQ": 300,
    "EveEpochs": 5,
    "EveSeed": 42,
}

ALIGN_CONFIG = {
    "RegWS": 1/3,
    "RegInit": 1,
    "Batchsize": 1,
    "LR": 200.0,
    "NIterWS": 100,
    "NIterInit": 5,
    "NEpochWS": 100,
    "LRDecay": 1,
    "Sqrt": True,
    "EarlyStopping": 10,
    "Selection": "None",
    "MaxLoad": None,
    "Wasserstein": True,
}

# graphMatching names the SAUL hash count SAULNumHash.
BENCHMARK_COLUMNS = {"sbox_width": "sbox_width", "rounds": "rounds", "num_hash_func": "SAULNumHash"}


def completed_settings(benchmark_path, setting_keys):
    """Settings already in benchmark.tsv; drops an unfinished last row left by an interruption."""
    if not benchmark_path.exists():
        return set()
    contents = benchmark_path.read_bytes()
    complete_lines = contents[:contents.rfind(b"\n") + 1]
    if not complete_lines:
        benchmark_path.unlink()
        return set()
    if complete_lines != contents:
        from pluribus_helpers.io_utils import atomic_output

        with atomic_output(benchmark_path) as temporary_path:
            temporary_path.write_bytes(complete_lines)
    rows = csv.DictReader(io.StringIO(complete_lines.decode("utf-8")), delimiter="\t")
    return {tuple(int(row[BENCHMARK_COLUMNS[key]]) for key in setting_keys) for row in rows}


def main():
    args = parse_attack_arguments("gma", __doc__)
    from graphMatching.main import run
    from pluribus_helpers.io_utils import sweep_run_directory

    run_dir = sweep_run_directory(args.output_dir)
    benchmark_path = run_dir / "benchmark.tsv"
    global_config = {**GLOBAL_CONFIG, "BenchmarkPath": str(benchmark_path)}
    settings = attack_settings(args)
    completed = completed_settings(benchmark_path, tuple(settings[0]))
    print(f"Writing benchmark results to {benchmark_path}", flush=True)
    for setting in settings:
        if tuple(setting.values()) in completed:
            continue
        print(f"GMA on {args.scheme} {setting}", flush=True)
        enc_config = {**ENC_CONFIGS[args.scheme], "AliceSecret": args.key,
                      **{BENCHMARK_COLUMNS[key]: value for key, value in setting.items()}}
        run(global_config.copy(), enc_config, EMB_CONFIG.copy(), ALIGN_CONFIG.copy())


if __name__ == "__main__":
    main()
