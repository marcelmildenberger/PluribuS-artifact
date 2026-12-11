#!/usr/bin/env python3
"""Record linkage with 1,024-bit SAUL (BreakingBAD artifact) on FakeName and Euro-CIS.

Records are linked by unique mutual-best encoded Dice. Each case is scored
twice: unprefixed columns keep only links with encoded Dice > 0.85 (SAUL's
published rule), ungated_* columns keep every mutual-best link. Results go to
<output-dir>/<suite>/summary.csv, with one checkpoint per case in cases/.

    python experiments/run_saul_linkage.py                 # k = 4 and 6, both suites
    python experiments/run_saul_linkage.py --suite fakename --smoke
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pluribus_helpers import linkage  # noqa: E402
from pluribus_helpers.config import (  # noqa: E402
    ALPHABET, CANONICAL_NUM_BITS, CANONICAL_Q, RESEARCH_SEED, SAUL_ENCODED_DICE_CUTOFF, SAUL_OUTPUT_BITS,
)
from pluribus_helpers.dataset import DatasetAdapter, DatasetSpec  # noqa: E402
from pluribus_helpers.io_utils import read_json_checkpoint, sha256, write_csv, write_json_atomic  # noqa: E402

# k=4 is SAUL's published setting and resists GMA; k=6 also resists NEPAL.
K_VALUES = (4, 6)
SECRET = f"probability-matrix-research:{RESEARCH_SEED + 11000}:key:0"


def encode(encoder, inputs):
    encoded = np.empty((len(inputs), SAUL_OUTPUT_BITS), dtype=bool)
    for start in range(0, len(inputs), 32):
        encoded[start:start + 32] = encoder.encode(inputs[start:start + 32], pass_oh=True)
    return encoded


def prepare_inputs(records, ids):
    """Bigram incidence vectors plus SAUL's (unset) unknown-bigram column."""
    adapter = DatasetAdapter(DatasetSpec(tuple(range(len(records[ids[0]])))))
    inputs = np.zeros((len(ids), CANONICAL_NUM_BITS + 1), dtype=bool)
    for start in range(0, len(ids), linkage.ENCODE_BATCH):
        batch = ids[start:start + linkage.ENCODE_BATCH]
        plain, _ = adapter.adapt(records[identifier] for identifier in batch).plain_matrix()
        inputs[start:start + len(batch), :-1] = plain
    return inputs


def score_links(left, right, left_ids, right_ids, truth, device):
    tile_shape = linkage.score_tile_shape(len(left), len(right), SAUL_OUTPUT_BITS, device)
    tiles = partial(linkage.dice_score_tiles, left, right, tile_shape, device)
    candidates = linkage.mutual_best_candidates(tiles, left_ids, right_ids)
    gated = linkage.evaluate_links((link for link in candidates if link[2] > SAUL_ENCODED_DICE_CUTOFF), truth)
    ungated = linkage.evaluate_links(candidates, truth)
    return dict(asdict(gated), **{f"ungated_{field}": value for field, value in asdict(ungated).items()})


def run_suite(args, suite, output_dir, common, encoders, device):
    settings = dict(common, suite=suite, smoke=args.smoke,
                    inputs={path.name: sha256(path) for path in linkage.suite_inputs(suite, args)})
    if suite == "fakename":
        settings.update(languages=list(args.languages), error_rates=list(args.error_rates))
    manifest = output_dir / "configuration.json"
    existing = read_json_checkpoint(manifest)
    if existing and any(existing.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Linkage settings differ from {manifest}. Choose another --output-dir")
    if not existing:
        write_json_atomic(manifest, dict(settings, linkage_device=device, workers=args.workers))

    rows = []
    loaded_records, prepared_inputs = [None, None], [None, None]
    id_positions, encoded_inputs = [{}, {}], [{}, {}]
    for case, left, right, left_ids, right_ids, truth in linkage.LINKAGE_CASES[suite](args):
        label = f"{case['dataset']}-{case['condition']}"
        paths = {k: output_dir / "cases" / f"{label}-k{k}.json" for k in encoders}
        case_rows = {k: read_json_checkpoint(path) for k, path in paths.items()}
        expected = dict(case, n_left=len(left_ids), n_right=len(right_ids))
        pending = [k for k, row in case_rows.items()
                   if row.get("k") != k or any(row.get(key) != value for key, value in expected.items())]
        if not pending:
            print(f"{label} · reused {len(case_rows)} cases", flush=True)
        else:
            indices = []
            for side, (records, ids) in enumerate(((left, left_ids), (right, right_ids))):
                if records is not loaded_records[side]:
                    source_ids = tuple(ids) if suite == "fakename" and args.smoke else tuple(records)
                    loaded_records[side] = records
                    id_positions[side] = {identifier: index for index, identifier in enumerate(source_ids)}
                    encoded_inputs[side].clear()
                    prepared_inputs[side] = prepare_inputs(records, source_ids)
                indices.append(np.array([id_positions[side][identifier] for identifier in ids]))
            truth = truth or linkage.identifier_true_pairs(left_ids, right_ids)
            for k in pending:
                print(f"{label} k={k} · {len(left_ids):,} × {len(right_ids):,}", flush=True)
                encoded = []
                for side, selection in enumerate(indices):
                    matrix = encoded_inputs[side].get(k)
                    if matrix is None:
                        matrix = encode(encoders[k], prepared_inputs[side])
                        # Each corrupted FakeName file appears in a single case, so only cache the clean side.
                        if suite != "fakename" or side == 0:
                            encoded_inputs[side][k] = matrix
                    encoded.append(matrix[selection])
                row = dict(expected, k=k, linkage_device=device,
                           **score_links(*encoded, left_ids, right_ids, truth, device))
                write_json_atomic(paths[k], row)
                case_rows[k] = row
                print(f"{label} k={k} · F1 {row['f1']:.3%} with Dice cutoff, "
                      f"{row['ungated_f1']:.3%} without", flush=True)
        rows.extend(case_rows.values())
    write_csv(output_dir / "summary.csv", rows)
    print(f"{suite} results: {output_dir / 'summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    linkage.add_common_arguments(parser)
    parser.add_argument("--k-values", nargs="+", type=int, default=list(K_VALUES), metavar="K",
                        help="SAUL hash counts (default: %(default)s)")
    args = parser.parse_args()
    args.seed = RESEARCH_SEED
    args.languages = tuple(dict.fromkeys(args.languages))
    args.error_rates = sorted(set(args.error_rates))
    k_values = sorted(set(args.k_values))
    output_dir = (args.output_dir or ROOT / ("outputs/saul_linkage" + ("_smoke" if args.smoke else ""))).resolve()
    os.environ.setdefault("NUMBA_CACHE_DIR", str(output_dir / "numba_cache"))
    import numba as nb
    from BreakingBAD.encoders.saul_encoder import SaulEncoder

    args.workers = min(args.workers or linkage.available_cpus(), nb.config.NUMBA_NUM_THREADS)
    nb.set_num_threads(args.workers)
    common = dict(seed=args.seed, secret=SECRET, charset=ALPHABET, input_bits=CANONICAL_NUM_BITS,
                  output_bits=SAUL_OUTPUT_BITS, K_values=k_values, encoded_dice_cutoff=SAUL_ENCODED_DICE_CUTOFF,
                  tie_policy="reject")
    suites = linkage.SUITES if args.suite == "all" else (args.suite,)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (output_dir / ".lock").open("a") as lock, threadpool_limits(limits=args.workers, user_api="blas"):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for suite in suites:
                linkage.suite_inputs(suite, args)
            device = linkage.select_linkage_device(args.device)
            encoders = {k: SaulEncoder(secret=SECRET, ngram_size=CANONICAL_Q, mh_length=SAUL_OUTPUT_BITS,
                                       num_hash_func=k, workers=args.workers, charset=ALPHABET)
                        for k in k_values}
            for suite in suites:
                run_suite(args, suite, output_dir / suite, common, encoders, device)
    except BlockingIOError:
        parser.error(f"another process is already writing to {output_dir}")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
