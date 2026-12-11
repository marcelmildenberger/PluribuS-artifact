#!/usr/bin/env python3
"""Neural pattern learning attack (NEPAL) on PluribuS or SAUL, using the nepal submodule.

NEPAL learns to reconstruct a record's bigrams from its encoding. It trains on
800 of the 1,000 records (640 training, 160 validation, with hyperparameter
search) and reports the mean per-record Dice on the 200 held-out records.
Each setting writes encoded.tsv, the NEPAL outputs and result.json in its own
folder; benchmark.tsv collects all settings.

    python experiments/run_nepal.py --scheme pluribus
    python experiments/run_nepal.py --scheme saul
"""

import csv
import json
import traceback
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from attack_common import (ATTACK_DATA, QID_COLUMNS, RECORD_ID_COLUMN, attack_settings, attack_workers, encode,
                           load_attack_records, parse_attack_arguments)

GLOBAL_CONFIG = {
    "Data": ATTACK_DATA,
    "Overlap": 0.8,  # Without the graph matching stage, NEPAL trains on this share of the records.
    "DropFrom": "Alice",
    "Verbose": True,
    "MatchingMetric": "cosine",
    "Matching": "MinWeight",
    "SaveAliceEncs": False,
    "SaveEveEncs": False,
    "DevMode": False,
    "BenchMode": True,
    "SaveResults": True,
    "UseGPU": True,
    "SaveModel": False,
    "SavePredictions": True,
    "UseNoisyDatasets": True,
    "GraphMatchingAttack": False,
    "RandomSeed": 42,
}

NEPAL_CONFIG = {
    "ParallelTrials": 4,
    "TrainSize": 0.8,
    "Patience": 5,
    "MinDelta": 1e-4,
    "NumSamples": 75,
    "Epochs": 25,
    "MetricToOptimize": "average_dice",
    "MatchingTechnique": "dice_only",
    "EarlyStopThreshold": 0.95,
}

ENC_CONFIGS = {
    "pluribus": {"AliceAlgo": "PluribuS", "AliceMetric": "hamming_distance", "input_mode": "minhash"},
    "saul": {"AliceAlgo": "Saul", "AliceMetric": "dice", "SAULLength": 1024},
}
ENC_COMMON = {"AliceN": 2, "EveAlgo": None, "EveSecret": "ATotallyDifferentString42", "EveN": 2, "EveMetric": "dice"}

# Not used without the graph matching stage, but part of NEPAL's configuration.
EMB_CONFIG = {
    "Algo": "Node2Vec",
    "AliceQuantile": 0.9, "AliceDiscretize": False, "AliceDim": 128, "AliceContext": 10, "AliceNegative": 1,
    "AliceNormalize": True, "EveQuantile": 0.9, "EveDiscretize": False, "EveDim": 128, "EveContext": 10,
    "EveNegative": 1, "EveNormalize": True, "AliceWalkLen": 100, "AliceNWalks": 20, "AliceP": 250, "AliceQ": 300,
    "AliceEpochs": 5, "AliceSeed": 42, "EveWalkLen": 100, "EveNWalks": 20, "EveP": 250, "EveQ": 300,
    "EveEpochs": 5, "EveSeed": 42,
}
ALIGN_CONFIG = {
    "RegWS": 1/3, "RegInit": 1, "Batchsize": 1, "LR": 200.0, "NIterWS": 100, "NIterInit": 5, "NEpochWS": 100,
    "LRDecay": 1, "Sqrt": True, "EarlyStopping": 10, "Selection": "None", "MaxLoad": None, "Wasserstein": True,
}

EXPECTED_SPLIT = (640, 160, 200)
VALIDATION_METRICS = ("average_dice", "average_precision", "average_recall", "average_f1", "total_val_loss",
                      "len_train", "len_val", "epochs")
COLUMNS = ["num_records", "num_bits", "len_train", "len_val", "len_test", *VALIDATION_METRICS[:5], "epochs",
           "test_dice", "test_precision", "test_recall", "test_f1", "error_stage", "error_type", "error_message"]


def job_name(scheme, setting):
    if scheme == "pluribus":
        return f"minhash_w{setting['sbox_width']}_r{setting['rounds']}"
    return f"saul_k{setting['num_hash_func']}"


def run_setting(args, setting, result, job_dir, plain, frame):
    """Encode, run NEPAL and collect its validation and held-out metrics into ``result``."""
    from nepal.nepal import run_nepal

    encoded_path = job_dir / "encoded.tsv"
    scheme_setting = {"SAULNumHash": setting["num_hash_func"]} if args.scheme == "saul" else setting
    enc_config = {**ENC_CONFIGS[args.scheme], "AliceSecret": args.key, **ENC_COMMON, **scheme_setting}
    config = {
        "GLOBAL_CONFIG": {**GLOBAL_CONFIG, "EncodedDataPath": str(encoded_path),
                          "DataDirectory": str(job_dir / "data"), "OutputDir": str(job_dir / "tuning")},
        "ENC_CONFIG": enc_config, "EMB_CONFIG": EMB_CONFIG.copy(), "ALIGN_CONFIG": ALIGN_CONFIG.copy(),
        "NEPAL_CONFIG": NEPAL_CONFIG.copy(),
    }
    from pluribus_helpers.io_utils import atomic_output, write_json_atomic

    write_json_atomic(job_dir / "config.json", {**config, "quasi_identifier_columns": QID_COLUMNS,
                                               "record_id_column": RECORD_ID_COLUMN})
    stage = "encoding"
    try:
        released = encode(args.scheme, args.key, setting, plain, workers=attack_workers(16))
        # NEPAL reads the label fields, then the bit string and the record ID as the last two columns.
        encoded = frame.loc[:, list(QID_COLUMNS)].assign(
            encoded_vector=["".join("1" if bit else "0" for bit in row) for row in released],
            **{RECORD_ID_COLUMN: plain.ids},
        )
        with atomic_output(encoded_path) as temporary_path:
            encoded.to_csv(temporary_path, sep="\t", index=False)
        result["num_records"], result["num_bits"] = released.shape

        stage = "tuning"
        run_nepal(**config, random_seed=GLOBAL_CONFIG["RandomSeed"], output_dir=str(job_dir / "tuning"),
                  _tune_only=False)

        stage = "collecting_metrics"
        best = json.loads((job_dir / "tuning/hyperparameteroptimization/best_result.json").read_text())
        result.update({metric: best[metric] for metric in VALIDATION_METRICS})
        result["len_test"] = result["num_records"] - result["len_train"] - result["len_val"]
        if (result["len_train"], result["len_val"], result["len_test"]) != EXPECTED_SPLIT:
            raise ValueError("Unexpected NEPAL dataset split")
        test = pd.read_csv(job_dir / "tuning/trained_model/metrics.csv").set_index("metric")["value"]
        result.update(test_dice=test["avg_dice"], test_precision=test["avg_precision"],
                      test_recall=test["avg_recall"], test_f1=test["avg_f1"], status="complete")
        print(f"Finished {setting}: validation Dice {result['average_dice']:.4f}, "
              f"held-out Dice {result['test_dice']:.4f}", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error_stage=stage, error_type=type(error).__name__, error_message=str(error))
        traceback.print_exc()


def main():
    args = parse_attack_arguments("nepal", __doc__)
    from pluribus_helpers.io_utils import atomic_output, read_json_checkpoint, sweep_run_directory, write_json_atomic

    plain, frame = load_attack_records()
    if len(frame) != sum(EXPECTED_SPLIT):
        raise ValueError(f"Expected {sum(EXPECTED_SPLIT)} records, got {len(frame)}")
    run_dir = sweep_run_directory(args.output_dir)
    benchmark_path = run_dir / "benchmark.tsv"
    results = [{**setting, "job_dir": job_name(args.scheme, setting), "mode": "full_pma", "status": "pending"}
               for setting in attack_settings(args)]
    columns = [*results[0], *COLUMNS]
    for result in results:
        previous = read_json_checkpoint(run_dir / result["job_dir"] / "result.json")
        if previous.get("status") == "complete" and all(previous.get(key) == value for key, value in result.items()
                                                        if key != "status"):
            result.update(previous)

    def write_benchmark():
        with atomic_output(benchmark_path) as temporary_path, \
                temporary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    write_benchmark()
    print(f"Writing benchmark results to {benchmark_path}", flush=True)
    for result in results:
        if result["status"] == "complete":
            continue
        job_dir = run_dir / result["job_dir"]
        if job_dir.exists():
            # Keep the partial outputs of an earlier attempt and retry with fresh Ray state.
            job_dir.rename(Path(mkdtemp(prefix=f".{job_dir.name}-", dir=run_dir)) / job_dir.name)
        setting = {key: result[key] for key in ("sbox_width", "rounds", "num_hash_func") if key in result}
        print(f"NEPAL on {args.scheme} {setting}", flush=True)
        run_setting(args, setting, result, job_dir, plain, frame)
        write_json_atomic(job_dir / "result.json", result)
        write_benchmark()
        if result["status"] == "interrupted":
            return 130

    failures = sum(result["status"] == "failed" for result in results)
    print(f"Sweep finished with {failures} failures. Results are in {run_dir}.", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
