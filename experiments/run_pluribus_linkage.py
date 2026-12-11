#!/usr/bin/env python3
"""Record linkage with PluribuS (MinHash input, b=3) on FakeName and Euro-CIS.

Records are linked by unique mutual-best encoded Hamming distance (HD). Each
case is scored twice: unprefixed columns keep every mutual-best link, gated_*
columns keep only links with HD at most the DDM output threshold, the smallest
HD that accepts at least 99% of the pairs of every similar row (plaintext
Dice > 0.85). Results go to <output-dir>/<suite>/results.csv, with one
checkpoint per case in cases/.

    python experiments/run_pluribus_linkage.py                 # r = 8 and 12, both suites
    python experiments/run_pluribus_linkage.py --suite fakename --smoke
"""

import argparse
import fcntl
import json
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PluribuS import KEY_SCHEDULE_VERSION, PluribuSEncoder  # noqa: E402
from pluribus_helpers import linkage  # noqa: E402
from pluribus_helpers.config import PLAINTEXT_DICE_THRESHOLD, RESEARCH_SEED, PluribuSConfig  # noqa: E402
from pluribus_helpers.dataset import DatasetAdapter, DatasetSpec  # noqa: E402
from pluribus_helpers.io_utils import sha256, write_csv, write_json_atomic  # noqa: E402
from pluribus_helpers.regions import MIN_MATCH_ACCEPTANCE, match_acceptance_cutoff  # noqa: E402

KEY = "SuperSecretSalt1337"
SBOX_WIDTH = 3
# r=8 is the first round count that resists GMA; r=12 also resists NEPAL.
DEFAULT_ROUNDS = (8, 12)
DDM_CACHE = ROOT / "outputs/ddm_cache"


def theoretical_cutoffs(config, round_counts):
    """Per round count: the DDM output threshold and the worst match-row acceptance there."""
    from scipy.linalg.blas import dgemm

    from pluribus_helpers.ddm import balanced_ps_kernel, jaccard_similarity_grid, minhash_jaccard_similarity_pmf

    hd_axis = np.arange(0, config.output_num_bits + 1, 2)
    jaccard = jaccard_similarity_grid()
    match_jaccard = PLAINTEXT_DICE_THRESHOLD / (2 - PLAINTEXT_DICE_THRESHOLD)
    channel = minhash_jaccard_similarity_pmf(jaccard[jaccard > match_jaccard], sketch_bits=len(hd_axis) - 1)
    kernel = balanced_ps_kernel(config.output_num_bits, config.sbox_width, cache_dir=DDM_CACHE)["kernel"]
    cutoffs = {}
    for rounds in range(1, max(round_counts) + 1):
        channel = dgemm(1.0, channel, kernel)
        if rounds in round_counts:
            cdf = np.minimum(channel.cumsum(axis=1), 1.0)
            cdf[:, -1] = 1.0
            cutoff, _, acceptance = match_acceptance_cutoff(cdf, hd_axis)
            cutoffs[rounds] = (cutoff, acceptance)
    return cutoffs


def map_records(encoder, records, ids):
    """Round inputs [x | 1 - x] of the records ``ids``, and the seconds spent."""
    start = perf_counter()
    adapter = DatasetAdapter(DatasetSpec(tuple(range(len(next(iter(records.values())))))))
    values = np.empty((len(ids), encoder.num_bits), dtype=np.uint8)
    for offset in range(0, len(ids), linkage.ENCODE_BATCH):
        batch = ids[offset:offset + linkage.ENCODE_BATCH]
        values[offset:offset + len(batch)] = encoder.input_vectors(
            adapter.adapt(records[identifier] for identifier in batch).index_sets)
    return values, perf_counter() - start


def apply_round(encoder, values, round_index):
    """Apply one round to ``values`` in place, in batches; returns the seconds spent."""
    start = perf_counter()
    for offset in range(0, len(values), linkage.ENCODE_BATCH):
        batch = slice(offset, offset + linkage.ENCODE_BATCH)
        values[batch] = encoder.apply_round(values[batch], round_index)
    return perf_counter() - start


def run_case(case_inputs, out, encoder, round_counts, cutoffs, device):
    case, left, right, left_ids, right_ids, truth = case_inputs
    label = f"{case['dataset']}-{case['condition']}"
    checkpoints = {rounds: out / "cases" / f"{label}-w{SBOX_WIDTH}-r{rounds}.json" for rounds in round_counts}
    rows = {rounds: json.loads(path.read_text()) for rounds, path in checkpoints.items() if path.is_file()}
    if len(rows) == len(checkpoints):
        print(f"{label} · reused {len(rows)} results", flush=True)
        return [rows[rounds] for rounds in round_counts]

    truth = truth or linkage.identifier_true_pairs(left_ids, right_ids)
    a, left_seconds = map_records(encoder, left, left_ids)
    b, right_seconds = map_records(encoder, right, right_ids)
    pending = [rounds for rounds in round_counts if rounds not in rows]
    # Apply the rounds one at a time and score each requested prefix.
    for rounds in range(max(pending) + 1):
        if rounds:
            left_seconds += apply_round(encoder, a, rounds - 1)
            right_seconds += apply_round(encoder, b, rounds - 1)
        if rounds not in pending:
            continue
        print(f"{label} · b={SBOX_WIDTH}, r={rounds} · {len(a):,} × {len(b):,}", flush=True)
        tile_shape = linkage.score_tile_shape(len(a), len(b), a.shape[1], device)
        start = perf_counter()
        # Balanced vectors have HD = N - 2 * overlap: the largest overlap is the smallest HD.
        tiles = partial(linkage.binary_overlap_tiles, a, b, tile_shape, device)
        links = linkage.mutual_best_candidates(tiles, left_ids, right_ids)
        cutoff, acceptance = cutoffs[rounds]
        gated = linkage.evaluate_links((link for link in links if encoder.num_bits - 2 * link[2] <= cutoff), truth)
        result = dict(
            **case, scheme="PluribuS", input_mode="minhash", sbox_width=SBOX_WIDTH, rounds=rounds,
            output_bits=encoder.num_bits, n_left=len(a), n_right=len(b), encode_left_seconds=left_seconds,
            encode_right_seconds=right_seconds, linkage_device=device, match_seconds=perf_counter() - start,
            **asdict(linkage.evaluate_links(links, truth)),
            encoded_hd_cutoff=cutoff, minimum_linkage=acceptance,
            **{f"gated_{field}": value for field, value in asdict(gated).items()},
        )
        write_json_atomic(checkpoints[rounds], result)
        rows[rounds] = result
    return [rows[rounds] for rounds in round_counts]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    linkage.add_common_arguments(parser)
    parser.add_argument("--rounds", nargs="+", type=int, default=list(DEFAULT_ROUNDS),
                        help="round counts (default: %(default)s)")
    args = parser.parse_args()
    args.seed = RESEARCH_SEED
    args.languages = tuple(dict.fromkeys(args.languages))
    args.error_rates = sorted(set(args.error_rates))
    round_counts = sorted(set(args.rounds))
    if round_counts[0] < 1:
        parser.error("round counts must be positive")
    args.workers = args.workers or linkage.available_cpus()
    suites = list(linkage.SUITES) if args.suite == "all" else [args.suite]
    try:
        inputs = {suite: {path.name: sha256(path) for path in linkage.suite_inputs(suite, args)} for suite in suites}
        device = linkage.select_linkage_device(args.device)
    except ValueError as error:
        parser.error(str(error))

    output_dir = (args.output_dir or ROOT / ("outputs/pluribus_linkage" + ("_smoke" if args.smoke else ""))).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = PluribuSConfig(input_mode="minhash", sbox_width=SBOX_WIDTH, rounds=max(round_counts))
    manifest = dict(
        suites=suites, inputs=inputs, smoke=args.smoke, seed=args.seed, languages=list(args.languages),
        error_rates=args.error_rates, encoder=dict(key=KEY, input_mode="minhash", sbox_width=SBOX_WIDTH),
        key_schedule_version=KEY_SCHEDULE_VERSION, rounds=round_counts, tie_policy="reject",
        score="encoded Hamming distance", plaintext_dice_cutoff=PLAINTEXT_DICE_THRESHOLD,
        minimum_linkage_target=MIN_MATCH_ACCEPTANCE,
    )
    print(f"Writing linkage results under {output_dir} using {device}", flush=True)
    with (output_dir / ".lock").open("a") as lock, threadpool_limits(limits=args.workers, user_api="blas"):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another process is already writing to {output_dir}")
        configuration = output_dir / "configuration.json"
        if configuration.exists():
            saved = json.loads(configuration.read_text())
            if {key: value for key, value in saved.items() if key != "workers"} != manifest:
                parser.error(f"settings or inputs changed for {output_dir}. Choose a new --output-dir")
        write_json_atomic(configuration, dict(manifest, workers=args.workers))
        print("Computing the DDM output thresholds", flush=True)
        cutoffs = theoretical_cutoffs(config, round_counts)
        for rounds, (cutoff, acceptance) in cutoffs.items():
            print(f"  r={rounds}: HD <= {cutoff} (worst similar-row acceptance {acceptance:.4f})", flush=True)
        encoder = PluribuSEncoder(key=KEY, config=config, dataset_workers=args.workers)
        for suite in suites:
            results = []
            for case in linkage.LINKAGE_CASES[suite](args):
                results.extend(run_case(case, output_dir / suite, encoder, round_counts, cutoffs, device))
                write_csv(output_dir / suite / "results.csv", results)


if __name__ == "__main__":
    main()
