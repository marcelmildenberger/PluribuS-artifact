"""Record linkage on encodings: cohorts, tiled scoring and unique mutual-best matching.

Both schemes link the same cases. FakeName links each clean file
(eng/fra/ger, 100,000 records) with its copies at 0-100% records with
errors. Euro-CIS links the 26,625 ground-truth records with 10-100% of the
24,613 CIS records. A link is a pair of records that are each other's unique
best match; ties are rejected. Ground-truth identifiers only enter the
evaluation.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets/matching_eval"
EURO_TRUTH = "euro_ground_truth_prepro_fullatt.tsv"
EURO_CIS = "db2/euro_cis_prepro_fullatt.tsv"
LANGUAGES = ("eng", "fra", "ger")
ERROR_RATES = tuple(range(0, 101, 5))
SUITES = ("fakename", "euro")
ENCODE_BATCH = 4096
DEFAULT_SCORE_BLOCK_PAIRS = 4_000_000
MAX_SCORE_BLOCK_PAIRS = 32_000_000

Link = tuple[str, str, float]


# ----- Cohorts ------------------------------------------------------------------------------

def read_records(path, id_field, expected_size):
    """Records of a TSV whose last column is the identifier, as {id: attribute tuple}."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, [])
        if len(header) < 2 or header[-1] != id_field:
            raise ValueError(f"{path}: expected attributes followed by {id_field!r}")
        records = {}
        for line, row in enumerate(reader, 2):
            if len(row) != len(header) or not row[-1] or row[-1] in records:
                raise ValueError(f"{path}:{line}: malformed record or missing/duplicate identifier")
            records[row[-1]] = tuple(row[:-1])
    if len(records) != expected_size:
        raise ValueError(f"{path}: expected {expected_size:,} records, found {len(records):,}")
    return header[:-1], records


def fakename_cases(args):
    """Yield (case, left records, right records, left ids, right ids, truth) per language and error rate.

    ``args`` provides ``languages``, ``error_rates``, ``seed`` and ``smoke``
    (128 records per language instead of all 100,000).
    """
    for language in args.languages:
        headers, left = read_records(DATA_DIR / f"fakename_{language}.tsv", "id", 100_000)
        left_ids = np.array(list(left))
        language_index = LANGUAGES.index(language)
        if args.smoke:
            selection_rng = np.random.default_rng([args.seed, language_index, 101])
            left_ids = selection_rng.choice(left_ids, size=128, replace=False)
        for error_rate in args.error_rates:
            path = DATA_DIR / f"db2/fakename_{language}_err_{error_rate}.tsv"
            variant_headers, right = read_records(path, "id", 100_000)
            if variant_headers != headers or left.keys() != right.keys():
                raise ValueError(f"{path}: expected the same attribute order and identifiers as the clean file")
            rng = np.random.default_rng([args.seed, language_index, error_rate])
            right_ids = left_ids if args.smoke else np.array(list(right))
            case = dict(dataset=language, condition=error_rate, error_percent=error_rate)
            yield case, left, right, rng.permutation(left_ids), rng.permutation(right_ids), None


def euro_cases(args):
    """Yield the Euro-CIS cases: the full ground truth against 10%, ..., 100% of the CIS records.

    ``args`` provides ``euro_dir``, ``seed`` and ``smoke``.
    """
    headers, left = read_records(args.euro_dir / EURO_TRUTH, "uid", 26_625)
    cis_headers, right = read_records(args.euro_dir / EURO_CIS, "uid", 24_613)
    if cis_headers != headers or not right.keys() <= left.keys():
        raise ValueError("Euro-CIS requires the same attribute order and a ground-truth ID for each CIS row")
    left_ids, right_ids = np.array(list(left)), np.array(list(right))
    if args.smoke:
        rng = np.random.default_rng([args.seed, 101])
        right_ids = rng.choice(right_ids, size=128, replace=False)
        extras = rng.choice(sorted(left.keys() - right.keys()), size=10, replace=False)
        left_ids = np.concatenate((right_ids, extras))
        left = {identifier: left[identifier] for identifier in left_ids}
        right = {identifier: right[identifier] for identifier in right_ids}
    for percent in range(10, 101, 10):
        rng = np.random.default_rng([args.seed, percent])
        li, ri = rng.permutation(left_ids), rng.permutation(right_ids)
        ri = ri[:round(len(ri) * percent / 100)]
        case = dict(dataset="euro", condition=percent, sample_percent=percent, sampled_side="cis")
        yield case, left, right, li, ri, None


LINKAGE_CASES = {"fakename": fakename_cases, "euro": euro_cases}


def suite_inputs(suite, args):
    """The data files of a suite; raises ValueError naming the first missing file."""
    if suite == "fakename":
        inputs = [DATA_DIR / f"fakename_{language}.tsv" for language in args.languages]
        inputs += [DATA_DIR / f"db2/fakename_{language}_err_{rate}.tsv"
                   for language in args.languages for rate in args.error_rates]
    else:
        inputs = [args.euro_dir / name for name in (EURO_TRUTH, EURO_CIS)]
    for path in inputs:
        if not path.is_file():
            hint = (" (see 'Euro-CIS' in the README)" if suite == "euro"
                    else " (run python experiments/prepare.py)")
            raise ValueError(f"missing linkage input {path}{hint}")
    return inputs


def add_common_arguments(parser):
    """Command-line options shared by both linkage runners."""
    parser.add_argument("--suite", choices=("all", *SUITES), default="all")
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    parser.add_argument("--error-rates", nargs="+", type=int, choices=ERROR_RATES, default=ERROR_RATES,
                        metavar="PERCENT")
    parser.add_argument("--euro-dir", type=Path, default=os.environ.get("PLURIBUS_EURO_DIR") or DATA_DIR,
                        help="directory with the Euro-CIS files (default: datasets/matching_eval or PLURIBUS_EURO_DIR)")
    parser.add_argument("--smoke", action="store_true", help="link 128 records per case to test the setup")
    parser.add_argument("--device", default="auto", help="scoring device: auto (default), cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int, help="CPU threads (default: all available)")
    parser.add_argument("--output-dir", type=Path, help="results directory to create or resume")


# ----- Resources and tiled scoring ----------------------------------------------------------

def _resource_text(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _cgroup_paths():
    root = Path("/sys/fs/cgroup")
    for line in _resource_text(Path("/proc/self/cgroup")).splitlines():
        if line.startswith("0::"):
            path = (root / line[3:].lstrip("/")).resolve()
            return tuple(parent for parent in (path, *path.parents) if parent.is_relative_to(root))
    return ()


def available_cpus():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    limits = [affinity]
    for group in _cgroup_paths():
        quota = _resource_text(group / "cpu.max").split()
        if quota and quota[0] != "max":
            limits.append(max(1, int(quota[0]) // int(quota[1])))
    return min(limits)


def available_memory_bytes():
    limits = [int(line.split()[1]) * 1024
              for line in _resource_text(Path("/proc/meminfo")).splitlines() if line.startswith("MemAvailable:")]
    for group in _cgroup_paths():
        cap = _resource_text(group / "memory.max")
        used = _resource_text(group / "memory.current")
        if cap.isdecimal() and used.isdecimal():
            limits.append(max(0, int(cap) - int(used)))
    return min(limits) if limits else None


def select_linkage_device(requested):
    """'cpu' or a CUDA device; 'auto' uses CUDA when PyTorch can reach a GPU."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as error:
        if requested == "auto":
            return "cpu"
        raise ValueError("CUDA scoring requires a CUDA-enabled PyTorch installation") from error
    if not torch.cuda.is_available():
        if requested == "auto":
            return "cpu"
        raise ValueError("PyTorch cannot access a CUDA GPU")
    device = "cuda:0" if requested in ("auto", "cuda") else requested
    if int(device.partition(":")[2]) >= torch.cuda.device_count():
        raise ValueError(f"{device} is outside the visible CUDA devices")
    torch.set_float32_matmul_precision("highest")  # Exact float32 overlaps of binary vectors.
    return device


def score_tile_shape(n_left, n_right, width, device):
    """Rows and columns of one scoring tile, sized to the available (GPU) memory."""
    available_bytes = available_memory_bytes()
    if device != "cpu":
        import torch

        gpu_memory, _ = torch.cuda.mem_get_info(device)
        available_bytes = gpu_memory if available_bytes is None else min(available_bytes, gpu_memory)
    if available_bytes is None:
        return max(1, DEFAULT_SCORE_BLOCK_PAIRS // n_right), n_right
    # Keep each float32 input tile within 1/8 of the memory; allow 128 bytes per score cell.
    pairs = max(1, min(MAX_SCORE_BLOCK_PAIRS, available_bytes // 128))
    records = max(1, available_bytes // (8 * 4 * width))
    columns = min(n_right, pairs, records)
    return min(n_left, max(1, pairs // columns), records), columns


def binary_overlap_tiles(left, right, tile_shape, device):
    """Yield (row offset, column offset, shared one counts) for each tile of two binary matrices."""
    if device == "cpu":
        def to_float(bits):
            return bits.astype(np.float32)
    else:
        import torch

        def to_float(bits):
            return torch.as_tensor(bits, dtype=torch.float32, device=device)

    block_rows, block_cols = tile_shape
    for first_col in range(0, len(right), block_cols):
        cols = slice(first_col, min(first_col + block_cols, len(right)))
        b = to_float(right[cols])
        for first_row in range(0, len(left), block_rows):
            rows = slice(first_row, min(first_row + block_rows, len(left)))
            overlap = to_float(left[rows]) @ b.T  # Exact in float32 at these widths.
            if device != "cpu":
                overlap = overlap.cpu().numpy()
            yield first_row, first_col, overlap


def dice_scores(twice_shared, weight_sum):
    """Dice from pairwise counts; two empty vectors score zero."""
    twice_shared = np.asarray(twice_shared, dtype=np.float64)
    weight_sum = np.asarray(weight_sum)
    return np.divide(twice_shared, weight_sum, out=np.zeros_like(twice_shared), where=weight_sum != 0)


def dice_score_tiles(left, right, tile_shape, device):
    """Yield Dice scores tile by tile."""
    a_weights = left.sum(axis=1, dtype=np.float32)
    b_weights = right.sum(axis=1, dtype=np.float32)
    for row, col, overlap in binary_overlap_tiles(left, right, tile_shape, device):
        rows = slice(row, row + overlap.shape[0])
        cols = slice(col, col + overlap.shape[1])
        yield row, col, dice_scores(2 * overlap, a_weights[rows, None] + b_weights[cols])


# ----- Matching and evaluation ---------------------------------------------------------------

@dataclass(frozen=True)
class LinkageQuality:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    num_true_pairs: int
    num_predicted_pairs: int


def _update_bests(scores, row_start, column_start, best_indices, best_scores, best_ties):
    rows = slice(row_start, row_start + scores.shape[0])
    local_best = scores.argmax(axis=1)
    indices = column_start + local_best
    values = scores[np.arange(len(local_best)), local_best]
    current_indices, current_scores = best_indices[rows], best_scores[rows]
    higher = values > current_scores
    equal = values == current_scores
    local_ties = np.count_nonzero(scores == values[:, None], axis=1) > 1
    best_ties[rows] = np.where(higher, local_ties, best_ties[rows] | equal)
    better = higher | (equal & (indices < current_indices))
    current_indices[better] = indices[better]
    current_scores[better] = values[better]


def mutual_best_candidates(
    tiles: Callable[[], Iterable[tuple[int, int, np.ndarray]]],
    ids_a: Sequence[str],
    ids_b: Sequence[str],
) -> tuple[Link, ...]:
    """Pairs that are each other's unique highest score; records with tied maxima stay unlinked.

    ``tiles`` yields an exhaustive, non-overlapping tiling of the score matrix
    as (row offset, column offset, scores), so the full matrix never exists.
    """
    left_ids, right_ids = tuple(map(str, ids_a)), tuple(map(str, ids_b))
    n_left, n_right = len(left_ids), len(right_ids)
    if len(set(left_ids)) != n_left or len(set(right_ids)) != n_right:
        raise ValueError("identifiers must be unique on each side")
    if n_left == 0 or n_right == 0:
        return ()
    left_best = np.full(n_left, -1, dtype=np.intp)
    right_best = np.full(n_right, -1, dtype=np.intp)
    left_scores, right_scores = np.full(n_left, -np.inf), np.full(n_right, -np.inf)
    left_ties, right_ties = np.zeros(n_left, dtype=bool), np.zeros(n_right, dtype=bool)
    cells = 0
    for row, col, tile in tiles():
        tile = np.asarray(tile)
        if not np.isfinite(tile).all():
            raise ValueError("similarities must contain only finite values")
        _update_bests(tile, row, col, left_best, left_scores, left_ties)
        _update_bests(tile.T, col, row, right_best, right_scores, right_ties)
        cells += tile.size
    if cells != n_left * n_right:
        raise ValueError("similarity tiles must cover the score matrix")
    left_best[left_ties] = -1
    right_best[right_ties] = -1
    return tuple((left_ids[left], right_ids[int(right)], float(left_scores[left]))
                 for left, right in enumerate(left_best) if right >= 0 and right_best[right] == left)


def identifier_true_pairs(ids_a: Sequence[str], ids_b: Sequence[str]) -> frozenset[tuple[str, str]]:
    """True matches: records with the same identifier on both sides."""
    common = frozenset(map(str, ids_a)) & frozenset(map(str, ids_b))
    return frozenset((identifier, identifier) for identifier in common)


def evaluate_links(links: Iterable[Link], true_pairs: Iterable[tuple[str, str]]) -> LinkageQuality:
    predicted = {(str(left), str(right)) for left, right, _ in links}
    truth = {(str(left), str(right)) for left, right in true_pairs}
    true_positives = len(predicted & truth)
    false_positives = len(predicted - truth)
    false_negatives = len(truth - predicted)
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return LinkageQuality(precision=precision, recall=recall, f1=f1, true_positives=true_positives,
                          false_positives=false_positives, false_negatives=false_negatives,
                          num_true_pairs=len(truth), num_predicted_pairs=len(predicted))
