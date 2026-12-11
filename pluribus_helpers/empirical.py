"""Empirical measurements that the paper compares with the theoretical DDMs."""

from itertools import combinations, islice
from math import comb

import numpy as np


def _conditional_sbox_pairs(width, a, b, h, *, count, exhaustive, fold_reversals, rng):
    """Enumerate or sample distinct uniform pairs of width-bit words at fixed weights (a, b) and HD h."""
    overlap = (a+b-h)//2
    if exhaustive:
        for left_positions in combinations(range(width), a):
            left = sum(1 << position for position in left_positions)
            zero_positions = tuple(position for position in range(width) if not (left >> position) & 1)
            for shared in combinations(left_positions, overlap):
                shared_word = sum(1 << position for position in shared)
                for extra in combinations(zero_positions, b-overlap):
                    right = shared_word | sum(1 << position for position in extra)
                    if not fold_reversals or left <= right:
                        yield left, right
        return

    categories = np.repeat(np.arange(4, dtype=np.uint8),
                           (width-a-b+overlap, b-overlap, a-overlap, overlap))
    bit_weights = np.uint32(1) << np.arange(width, dtype=np.uint32)
    seen = set()
    while len(seen) < count:
        draw_count = min(4096, max(32, count-len(seen)))
        paired = rng.permuted(np.broadcast_to(categories, (draw_count, width)), axis=1)
        left = ((paired >> 1)*bit_weights).sum(axis=1)
        right = ((paired & 1)*bit_weights).sum(axis=1)
        # Keep first occurrences in draw order, so the sample stays uniform.
        if fold_reversals:
            left, right = np.minimum(left, right), np.maximum(left, right)
        for x, y in zip(left, right):
            pair = (int(x), int(y))
            if pair not in seen:
                seen.add(pair)
                yield pair
                if len(seen) == count:
                    return


def local_weight_sbox_experiment(tables, *, width: int, weight1: int, weight2: int,
                                 max_exhaustive_pairs: int, samples_per_hd: int,
                                 seed: int, batch_size: int = 4096, unordered: bool = False):
    """Measure the local DDM of concrete keyed S-boxes for inputs of fixed weights.

    Each row (input HD h) is enumerated when it has at most
    max(max_exhaustive_pairs, samples_per_hd) pairs, otherwise
    ``samples_per_hd`` distinct pairs are sampled uniformly. Every table sees
    the same pairs; ``empirical_kernel`` is the mean of the per-table DDMs.
    With ``unordered`` a pair and its reversal count once.
    """
    tables = np.asarray(tables)
    if tables.ndim != 2 or tables.shape[1] != 1 << width or not 0 <= min(weight1, weight2):
        raise ValueError('Require one width-bit lookup table per row and feasible weights')
    popcounts = np.fromiter((word.bit_count() for word in range(1 << width)), dtype=np.uint8, count=1 << width)
    if (np.any(popcounts[tables] != popcounts[None, :])
            or any(np.any(np.bincount(table, minlength=1 << width) != 1) for table in tables)):
        raise ValueError('Each supplied S-box must be a weight-preserving bijection')

    a, b = int(weight1), int(weight2)
    axis = np.arange(abs(a-b), min(a+b, 2*width-a-b)+1, 2, dtype=np.int32)
    populations = np.array([
        comb(width, a)*comb(a, (a+b-int(h))//2)*comb(width-a, b-(a+b-int(h))//2)
        for h in axis
    ], dtype=np.int64)
    fold_reversals = unordered and a == b
    if fold_reversals:
        populations[axis > 0] //= 2
    exhaustive = populations <= max(max_exhaustive_pairs, samples_per_hd)
    row_counts = np.where(exhaustive, populations, samples_per_hd)
    counts = np.zeros((len(tables), len(axis), len(axis)), dtype=np.int64)
    for row, h in enumerate(axis):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), width, a, b, int(h)]))
        pairs = _conditional_sbox_pairs(width, a, b, int(h), count=int(row_counts[row]),
                                        exhaustive=bool(exhaustive[row]), fold_reversals=fold_reversals, rng=rng)
        while True:
            batch = list(islice(pairs, batch_size))
            if not batch:
                break
            words = np.asarray(batch, dtype=np.int32)
            distances = popcounts[tables[:, words[:, 0]] ^ tables[:, words[:, 1]]]
            for key_index, output_hd in enumerate(distances):
                counts[key_index, row] += np.bincount(output_hd, minlength=width+1)[axis]
    if not np.all(counts.sum(axis=2) == row_counts[None, :]):
        raise ArithmeticError('Measured output distances escaped the feasible local axis')
    kernels = counts / row_counts[None, :, None]
    return dict(hd_axis=axis, empirical_kernel=kernels.mean(axis=0), row_counts=row_counts,
                exhaustive_rows=exhaustive)


def sample_complemented_pairs(input_hd_values, *, num_bits: int, samples_per_hd: int, seed: int):
    """Random pairs of balanced vectors [x | 1 - x] at exact even HDs.

    Draws uniform half-length vectors, flips exactly h/2 bits and complements.
    Returns the left and right vectors and the HD of each pair.
    """
    distances = np.asarray(input_hd_values)
    plain_length = num_bits // 2
    if num_bits % 2 or np.any((distances < 0) | (distances > num_bits) | (distances % 2)):
        raise ValueError('Require an even length and feasible even HDs')
    shape = (len(distances), samples_per_hd, plain_length)
    left = np.empty(shape, dtype=np.uint8)
    right = np.empty_like(left)
    for row, distance in enumerate(distances):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(distance)]))
        left[row] = rng.integers(0, 2, size=shape[1:], dtype=np.uint8)
        right[row] = left[row]
        for sample in right[row]:
            sample[rng.choice(plain_length, size=int(distance) // 2, replace=False)] ^= 1
    return (np.concatenate((left, 1 - left), axis=2).reshape(-1, num_bits),
            np.concatenate((right, 1 - right), axis=2).reshape(-1, num_bits),
            np.repeat(distances, samples_per_hd))
