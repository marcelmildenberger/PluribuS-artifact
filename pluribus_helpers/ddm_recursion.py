"""One-round DDM by layered recursion over S-box blocks (compiled with Numba).

A state (a, b, c, d) counts the remaining paired coordinates of the categories
00, 01, 10, 11 of two balanced vectors. Taking one width-b block from R
remaining coordinates chooses an allocation (t00, t01, t10, t11) with
probability prod_i binom(count_i, t_i) / binom(R, b); the block's local HD law
then shifts the HD law of the remaining coordinates. Processing one layer of
blocks at a time yields the exact balanced DDM without any independence
approximation. It gives the same matrix as ``ddm.balanced_ps_kernel`` (Fourier
inversion), which is much faster; this module serves as the reference method in
the construction-time benchmark.
"""

from math import comb
from time import perf_counter

import numba as nb
from numba import njit, prange
import numpy as np

from .ddm import weight_pair_output_pmf


BACKEND_VERSION = "balanced-ps-wide-layered-dp-v1"


@njit(cache=True, fastmath=False)
def _layer_layout(remaining, half):
    """Enumerate reachable canonical states and pack their feasible HD axes."""
    side = remaining // 2 + 1
    state_count = 0
    for a in range(side):
        for b in range(max(0, remaining - half - a), side - a):
            state_count += remaining - 2 * a - 2 * b + 1

    states = np.empty((state_count, 4), dtype=np.int64)
    starts = np.full((side, side), -1, dtype=np.int64)
    offsets = np.empty(state_count + 1, dtype=np.int64)
    lower_hd = np.empty(state_count, dtype=np.int64)
    state = 0
    offsets[0] = 0
    for a in range(side):
        for b in range(max(0, remaining - half - a), side - a):
            starts[a, b] = state
            for c in range(b, remaining - 2 * a - b + 1):
                d = remaining - a - b - c
                states[state, 0] = a
                states[state, 1] = b
                states[state, 2] = c
                states[state, 3] = d
                if b + c == 0:
                    # Equal inputs remain equal, irrespective of their weight.
                    low, length = 0, 1
                else:
                    # Weights are c+d and b+d: HD ranges from c-b to R-(d-a),
                    # in steps of two. Exclude zero for distinct inputs.
                    low = c - b
                    if low == 0:
                        low = 2  # Distinct equal-weight inputs cannot collide.
                    high = remaining - (d - a)
                    length = (high - low) // 2 + 1
                lower_hd[state] = low
                offsets[state + 1] = offsets[state] + length
                state += 1
    return states, starts, offsets, lower_hd


def _local_transitions(width):
    allocations, distances, probabilities, sizes = [], [], [], []
    max_support = width // 2 + 1
    for c00 in range(width + 1):
        for c01 in range(width - c00 + 1):
            for c10 in range(width - c00 - c01 + 1):
                c11 = width - c00 - c01 - c10
                law = weight_pair_output_pmf(width, c10 + c11, c01 + c11, c01 + c10 == 0)
                support = np.flatnonzero(law)
                allocations.append((c00, c01, c10, c11))
                distances.append([*support, *([0] * (max_support - len(support)))])
                probabilities.append([*law[support], *([0.0] * (max_support - len(support)))])
                sizes.append(len(support))
    return (np.asarray(allocations, dtype=np.int64), np.asarray(distances, dtype=np.int64),
            np.asarray(probabilities, dtype=np.float64), np.asarray(sizes, dtype=np.int64))


@njit(parallel=True, cache=True, fastmath=False)
def _evaluate_layer(inverse_denominator, states, offsets, lower_hd, values,
                    previous_starts, previous_offsets, previous_lower_hd, previous_values,
                    choices, allocations, local_distances, local_probabilities, local_sizes):
    for position in prange(states.shape[0]):
        state = np.int64(position)
        a, b, c, d = states[state, 0], states[state, 1], states[state, 2], states[state, 3]
        destination = offsets[state]
        if b + c == 0:
            values[destination] = 1.0
            continue
        length = offsets[state + 1] - destination
        low = lower_hd[state]
        for transition in range(allocations.shape[0]):
            t00, t01 = allocations[transition, 0], allocations[transition, 1]
            t10, t11 = allocations[transition, 2], allocations[transition, 3]
            if t00 > a or t01 > b or t10 > c or t11 > d:
                continue
            probability = inverse_denominator
            probability *= choices[a, t00]
            probability *= choices[b, t01]
            probability *= choices[c, t10]
            probability *= choices[d, t11]

            a0, d0 = a - t00, d - t11
            b0, c0 = b - t01, c - t10
            if a0 > d0:
                a0, d0 = d0, a0
            if b0 > c0:
                b0, c0 = c0, b0
            suffix = previous_starts[a0, b0] + c0 - b0
            source = previous_offsets[suffix]
            source_length = previous_offsets[suffix + 1] - source
            for term in range(local_sizes[transition]):
                local_hd = local_distances[transition, term]
                coefficient = probability * local_probabilities[transition, term]
                shift = (previous_lower_hd[suffix] + local_hd - low) // 2
                first = max(0, -shift)
                last = min(source_length, length - shift)
                for index in range(first, last):
                    values[destination + shift + index] += coefficient * previous_values[source + index]


def balanced_ps_kernel(num_bits: int, width: int, *, threads: int | None = None):
    """One-round DDM of N-bit balanced vectors with width-b S-boxes, by layered recursion.

    Returns a dict with ``hd_axis``, ``kernel`` and ``diagnostics``, like
    ``ddm.balanced_ps_kernel``. Run ``warmup`` first to exclude JIT compilation
    from timings.
    """
    if (not isinstance(num_bits, (int, np.integer)) or num_bits < 2 or num_bits % 2
            or not isinstance(width, (int, np.integer)) or not 2 <= width < 20
            or num_bits % width):
        raise ValueError("Require even N tiled by width-2..19 boxes")
    previous_threads = nb.get_num_threads()
    active_threads = previous_threads if threads is None else int(threads)
    if not 1 <= active_threads <= nb.config.NUMBA_NUM_THREADS:
        raise ValueError("threads must lie between 1 and NUMBA_NUM_THREADS")
    started = perf_counter()
    n, width = int(num_bits), int(width)
    half = n // 2
    allocations, local_distances, local_probabilities, local_sizes = _local_transitions(width)
    choices = np.zeros((half + 1, width + 1), dtype=np.float64)
    choices[:, 0] = 1.0
    for chosen in range(1, width + 1):
        available = np.arange(chosen, half + 1, dtype=np.float64)
        choices[chosen:, chosen] = choices[chosen:, chosen - 1] * (available - chosen + 1) / chosen

    _, previous_starts, previous_offsets, previous_lower_hd = _layer_layout(0, half)
    previous_values = np.ones(1, dtype=np.float64)
    nb.set_num_threads(active_threads)
    try:
        for remaining in range(width, n + 1, width):
            states, starts, offsets, lower_hd = _layer_layout(remaining, half)
            values = np.zeros(int(offsets[-1]), dtype=np.float64)
            _evaluate_layer(1.0 / comb(remaining, width), states, offsets, lower_hd, values,
                            previous_starts, previous_offsets, previous_lower_hd, previous_values,
                            choices, allocations, local_distances, local_probabilities, local_sizes)
            previous_starts, previous_offsets = starts, offsets
            previous_lower_hd, previous_values = lower_hd, values

        axis = np.arange(0, n + 1, 2, dtype=np.int32)
        kernel = np.zeros((half + 1, half + 1), dtype=np.float64)
        for row in range(half + 1):
            state = int(previous_starts[half - row, row])
            first, last = previous_offsets[state:state + 2]
            first_column = int(previous_lower_hd[state] // 2)
            kernel[row, first_column:first_column + last - first] = previous_values[first:last]
    finally:
        nb.set_num_threads(previous_threads)

    axis.setflags(write=False)
    kernel.setflags(write=False)
    return dict(hd_axis=axis, kernel=kernel, diagnostics=dict(
        version=BACKEND_VERSION, num_bits=n, width=width, threads=active_threads,
        layers=n // width, local_allocations=len(allocations), elapsed_seconds=perf_counter() - started,
    ))


def warmup(width: int, *, threads: int | None = None) -> None:
    """Compile the kernels and start the thread pool on a tiny instance."""
    balanced_ps_kernel(2 * width, width, threads=threads)
