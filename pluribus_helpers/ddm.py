"""Difference-distribution matrices (DDMs) of PluribuS.

A DDM row is the output Hamming-distance (HD) law for one input HD (or, for the
MinHash input map, one plaintext Jaccard similarity). Its columns are the even
output HDs 0, 2, ..., N of an N-bit balanced vector.

* ``weight_pair_output_pmf``: local law of one weight-preserving S-box for
  two inputs of weights a and b.
* ``balanced_ps_kernel``: exact one-round DDM of an N-bit balanced vector,
  built by sparse Fourier coefficient extraction.
  ``ddm_recursion.balanced_ps_kernel`` computes the same matrix by layered recursion.
* ``kernel_probability_paths``: r-round DDMs as products of one-round DDMs.
* ``minhash_jaccard_similarity_pmf``: HD law of the complemented MinHash input,
  the channel that precedes the rounds for MinHash inputs.

The Fourier construction draws the paired-coordinate categories independently
with probabilities ((1-q)/2, q/2, q/2, (1-q)/2). Conditional on the final
category counts this is exactly the uniform common-permutation model. A local
generating function records the two category-count contrasts, the input HD and
the change in half-HD; raising it to the number of boxes accounts for the
independent boxes, and Fourier coefficient extraction conditions on the global
counts. Exponential tilting covers nearby input-HD rows in one calculation,
Chernoff bounds choose the Fourier periods and triangle bounds discard
negligible terms, so the only error is a truncation below ``tolerance`` per
row (plus floating-point roundoff, checked through row masses and the exact
one-round means).
"""

import json
from functools import lru_cache
from math import comb, factorial
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.linalg.blas import dgemm
from scipy.special import gammaln, logsumexp, xlogy
from scipy.stats import binom

from .config import MINHASH_SKETCH_BITS


_CACHE_VERSION = 'balanced-finite-population-fourier-v1'
JACCARD_GRID_INTERVALS = 1000


# ----- MinHash input channel ---------------------------------------------------------------

def jaccard_similarity_grid(intervals=JACCARD_GRID_INTERVALS):
    """Descending Jaccard similarities 1, ..., 0 in steps of 1/intervals."""
    if isinstance(intervals, bool) or not isinstance(intervals, Integral) or intervals < 1:
        raise ValueError('Require a positive integer number of grid intervals')
    return np.arange(intervals, -1, -1) / intervals


def minhash_jaccard_similarity_pmf(jaccard_similarity, *, sketch_bits=MINHASH_SKETCH_BITS):
    """HD law of complemented binary MinHash sketches at each Jaccard similarity.

    Each sketch bit differs with probability (1 - J) / 2, and complementing
    doubles the distance, so row J is 2 * Binomial(sketch_bits, (1 - J) / 2)
    on the axis 0, 2, ..., 2 * sketch_bits.
    """
    jaccard = np.asarray(jaccard_similarity, dtype=float)
    if np.any(~np.isfinite(jaccard) | (jaccard < 0) | (jaccard > 1)):
        raise ValueError('Expected Jaccard similarities in [0, 1]')
    return binom.pmf(np.arange(sketch_bits + 1), sketch_bits, ((1 - jaccard) / 2)[..., None])


# ----- Local S-box law ----------------------------------------------------------------------

@lru_cache(maxsize=None)
def weight_pair_output_pmf(width: int, a: int, b: int, identical: bool) -> np.ndarray:
    """Output-HD law of a uniform weight-preserving width-bit S-box for inputs of weights a and b.

    Identical inputs stay identical. For distinct inputs the outputs are a
    uniform pair of distinct words of weights a and b, so the HD law follows
    the hypergeometric overlap of their one positions.
    """
    pmf = np.zeros(width + 1, dtype=float)
    if identical:
        pmf[0] = 1.0
        return pmf
    denominator = comb(width, b) - int(a == b)
    if denominator <= 0:
        raise ValueError("Distinct inputs cannot occupy a singleton weight class")
    for overlap in range(max(0, a + b - width), min(a, b) + 1):
        if a == b and overlap == a:
            continue
        pmf[a + b - 2 * overlap] = comb(a, overlap) * comb(width - a, b - overlap) / denominator
    return pmf


def one_round_ps_mean_hd(input_hd_axis, *, num_bits: int, width: int):
    """Exact mean output HD of one round on N-bit balanced vectors, for each even input HD.

    Averages over the four-category block allocations induced by a uniform
    common permutation; linearity of expectation needs no independence
    assumption between blocks.
    """
    axis = np.asarray(input_hd_axis)
    if (num_bits % 2 or num_bits % width or not 2 <= width <= 19 or axis.ndim != 1
            or np.any((axis < 0) | (axis > num_bits) | (axis % 2))):
        raise ValueError('Require even N, a width 2..19 dividing N, and even input HDs')
    output_axis = np.arange(width + 1)
    allocations = []
    for c00 in range(width + 1):
        for c01 in range(width - c00 + 1):
            for c10 in range(width - c00 - c01 + 1):
                c11 = width - c00 - c01 - c10
                local_mean = weight_pair_output_pmf(width, c10 + c11, c01 + c11, c01 + c10 == 0) @ output_axis
                allocations.append(((c00, c01, c10, c11), float(local_mean)))
    denominator = comb(num_bits, width)
    result = np.zeros(len(axis), dtype=float)
    for row, distance in enumerate(axis):
        matching, differing = (num_bits - int(distance)) // 2, int(distance) // 2
        counts = (matching, differing, differing, matching)
        for allocation, local_mean in allocations:
            probability = 1.0
            for available, chosen in zip(counts, allocation):
                probability *= comb(available, chosen)
            result[row] += probability / denominator * local_mean
    return (num_bits // width) * result


# ----- One-round DDM by Fourier inversion ---------------------------------------------------

def _log_chernoff(values, probabilities, repetitions, threshold):
    """Upper bound log P(sum X >= threshold) for bounded i.i.d. X."""
    keep = probabilities > 0
    values, probabilities = values[keep], probabilities[keep]
    if threshold > repetitions * values.max():
        return -np.inf
    if threshold <= repetitions * np.dot(values, probabilities):
        return 0.0
    log_probabilities = np.log(probabilities)

    def tilted_mean(parameter):
        logs = log_probabilities + parameter * values
        return np.dot(values, np.exp(logs - logsumexp(logs)))

    lower, upper = 0.0, 1.0
    while repetitions * tilted_mean(upper) < threshold and upper < 128:
        upper *= 2
    for _ in range(45):
        middle = (lower + upper) / 2
        if repetitions * tilted_mean(middle) < threshold:
            lower = middle
        else:
            upper = middle
    return repetitions * logsumexp(log_probabilities + upper * values) - upper * threshold


def _local_outcomes(width, difference_probability):
    """Rows: (N00-N11, N01-N10, input HD, half-HD change, probability)."""
    q = difference_probability
    category_probabilities = np.array([(1-q)/2, q/2, q/2, (1-q)/2])
    outcomes = []
    for t00 in range(width+1):
        for t01 in range(width-t00+1):
            for t10 in range(width-t00-t01+1):
                t11 = width-t00-t01-t10
                counts = (t00, t01, t10, t11)
                mass = (factorial(width) / np.prod([factorial(count) for count in counts])
                        * np.prod(category_probabilities ** counts))
                if mass == 0:
                    continue
                h = t01+t10
                law = weight_pair_output_pmf(width, t10+t11, t01+t11, h == 0)
                for j in np.flatnonzero(law):
                    outcomes.append((t00-t11, t01-t10, h, (int(j)-h)//2, mass*law[j]))
    outcomes = np.asarray(outcomes, dtype=float)
    outcomes[:, 4] /= outcomes[:, 4].sum()
    return outcomes


def _phase_bound(outcomes, phases, fixed_columns, varying_column):
    """Triangle bound uniform over the other three Fourier phases."""
    groups = {}
    for row in outcomes:
        key = tuple(row[column] for column in fixed_columns)
        if key not in groups:
            groups[key] = np.zeros(len(phases), dtype=complex)
        groups[key] += row[4] * np.exp(-1j * phases * row[varying_column])
    return np.minimum(1.0, np.abs(list(groups.values())).sum(axis=0))


def _input_log_mass(num_bits, center):
    """P(A=B=n/2, H=2d) under the tilted i.i.d. category distribution."""
    half = num_bits//2
    distances = np.arange(half+1)
    q = center/half
    return (gammaln(num_bits+1) - 2*gammaln(half-distances+1) - 2*gammaln(distances+1)
            + xlogy(num_bits-2*distances, (1-q)/2) + xlogy(2*distances, q/2))


def _kernel_tile(num_bits, width, center, rows, tolerance):
    """Extract a group of rows using one tilted local generating function."""
    half, boxes = num_bits//2, num_bits//width
    all_distances = np.arange(half+1)
    q = center/half
    log_mass = _input_log_mass(num_bits, center)
    minimum_log_mass = float(log_mass[rows].min())
    log_drop_threshold = np.log(tolerance / (20*(half+1))) + minimum_log_mass
    log_alias_threshold = np.log(tolerance / 20) + minimum_log_mass

    # Periodic coefficient extraction aliases nonzero multiples of the periods.
    # Bound the probability of those events before conditioning on a row.
    weight_periods, weight_log_bounds = [], []
    for fraction in (1-q, q):
        period = 1 if fraction == 0 else 2
        while True:
            bound = np.log(2) + _log_chernoff(
                np.array([-1.0, 0, 1]), np.array([fraction/2, 1-fraction, fraction/2]),
                num_bits, period,
            )
            if bound <= log_alias_threshold:
                break
            period *= 2
        weight_periods.append(period)
        weight_log_bounds.append(bound)

    input_period = 1
    while True:
        alias_logs = []
        for distance in rows:
            others = all_distances[(all_distances-distance) % input_period == 0]
            others = others[others != distance]
            alias_logs.append(logsumexp(log_mass[others])-log_mass[distance]
                              if len(others) else -np.inf)
        if max(alias_logs) < np.log(tolerance/20):
            break
        input_period *= 2

    outcomes = _local_outcomes(width, q)
    maximum_change = width//2
    changes = np.arange(-maximum_change, maximum_change+1)
    change_probabilities = np.array([outcomes[outcomes[:, 3] == value, 4].sum() for value in changes])
    change_center = int(round(boxes * np.dot(changes, change_probabilities)))
    output_period = 2
    while True:
        upper = _log_chernoff(changes.astype(float), change_probabilities,
                              boxes, change_center+output_period//2)
        lower = _log_chernoff(-changes.astype(float), change_probabilities,
                              boxes, -change_center+output_period//2)
        if np.logaddexp(upper, lower) < log_alias_threshold:
            break
        output_period *= 2

    alpha = 2*np.pi*np.fft.fftfreq(input_period)
    beta = 2*np.pi*np.fft.fftfreq(output_period)
    input_bound = _phase_bound(outcomes, alpha/2, (0, 1, 3), 2)
    output_bound = _phase_bound(outcomes, beta, (0, 1, 2), 3)
    input_logs = boxes*np.log(np.maximum(input_bound, 1e-300))
    output_logs = boxes*np.log(np.maximum(output_bound, 1e-300))
    input_indices = np.flatnonzero(input_logs >= log_drop_threshold)
    output_indices = np.flatnonzero(output_logs >= log_drop_threshold)

    # For fixed local HD h, contrast parities are (k-h, h) modulo two.
    # Evaluate one quadrant and restore the other quadrants by parity.
    period00, period01 = weight_periods
    size00, size01 = max(1, period00//2), max(1, period01//2)
    coefficients = np.zeros((width+1, len(changes), size00, size01), dtype=complex)
    for d00, d01, h, change, probability in outcomes:
        h, change = int(h), int(change)
        index00 = ((int(d00)-(width-h) % 2)//2) % size00
        index01 = ((int(d01)-h % 2)//2) % size01
        coefficients[h, change+maximum_change, index00, index01] += probability
    coefficients = np.fft.fft2(coefficients, axes=(-2, -1))
    weight_bound = np.minimum(1.0, np.abs(coefficients).sum(axis=(0, 1)))
    weight_logs = boxes*np.log(np.maximum(weight_bound, 1e-300))
    retained = weight_logs >= log_drop_threshold
    index00, index01 = np.nonzero(retained)
    selected = coefficients[:, :, index00, index01].transpose(2, 0, 1)
    theta, phi = 2*np.pi*index00/period00, 2*np.pi*index01/period01
    local_hd = np.arange(width+1)
    selected *= np.exp(-1j * (theta[:, None]*((width-local_hd) % 2)
                              + phi[:, None]*(local_hd % 2)))[:, :, None]

    characteristic = np.zeros((input_period, output_period), dtype=complex)
    subtotal = np.zeros((len(input_indices), len(output_indices)), dtype=complex)
    input_phase = np.exp(-0.5j*alpha[input_indices])[None, :, None]
    output_phase = np.exp(-1j*changes[:, None]*beta[output_indices])
    for start in range(0, len(selected), 16):
        local = np.einsum('nhd,df->nhf', selected[start:start+16], output_phase, optimize=False)
        positive = np.zeros((len(local), len(input_indices), len(output_indices)), dtype=complex)
        negative = np.zeros_like(positive)
        for h in range(width, -1, -1):
            positive = positive*input_phase + local[:, h, None, :]
            negative = negative*(-input_phase) + local[:, h, None, :]
        # The even part enforces integer whole-vector half-HD.
        subtotal += (np.power(positive, boxes) + np.power(negative, boxes)).sum(axis=0)/2
    subtotal /= size00*size01
    subtotal *= np.exp(1j*(alpha[input_indices, None]*center
                           + beta[None, output_indices]*change_center))
    characteristic[np.ix_(input_indices, output_indices)] = subtotal
    joint = np.fft.ifft2(characteristic).real

    result = np.zeros((len(rows), half+1))
    change_axis = np.rint(np.fft.fftfreq(output_period)*output_period).astype(int) + change_center
    for index, distance in enumerate(rows):
        output_distances = distance+change_axis
        feasible = (output_distances >= 0) & (output_distances <= half)
        result[index, output_distances[feasible]] = (
            joint[(distance-center) % input_period, feasible] / np.exp(log_mass[distance])
        )

    dropped = (np.exp(input_logs[input_logs < log_drop_threshold]).sum()/input_period
               + np.exp(output_logs[output_logs < log_drop_threshold]).sum()/output_period
               + np.exp(weight_logs[~retained]).sum()/(size00*size01))
    alias_bound = (np.exp(logsumexp(weight_log_bounds)-minimum_log_mass)
                   + np.exp(max(alias_logs)) + 2*np.exp(np.logaddexp(upper, lower)-minimum_log_mass))
    return result, alias_bound+(half+1)*dropped/np.exp(minimum_log_mass)


def _load_cached_kernel(cache_path, num_bits, width, tolerance):
    with np.load(cache_path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata']))
        axis, kernel = saved['hd_axis'], saved['kernel']
    if (metadata['version'] != _CACHE_VERSION or metadata['tolerance'] != tolerance
            or metadata['num_bits'] != num_bits or metadata['width'] != width
            or not np.array_equal(axis, np.arange(0, num_bits+1, 2))
            or kernel.shape != (len(axis), len(axis)) or not np.all(np.isfinite(kernel))
            or np.any(kernel < 0) or not np.allclose(kernel.sum(axis=1), 1, atol=1e-12, rtol=0)):
        raise ValueError(f'Invalid DDM cache: {cache_path}')
    return axis, kernel, metadata


def balanced_ps_kernel(num_bits, width, *, tolerance=1e-10, cache_dir=None):
    """One-round DDM of N-bit balanced vectors with width-b S-boxes, by Fourier inversion.

    Returns a dict with ``hd_axis`` (0, 2, ..., N), the row-stochastic
    ``kernel`` and construction ``diagnostics``. ``tolerance`` bounds the
    row-L1 truncation error. With ``cache_dir`` the DDM is stored as NPZ and
    reused by later calls.
    """
    if (not isinstance(num_bits, (int, np.integer)) or num_bits < 2 or num_bits % 2
            or not isinstance(width, (int, np.integer)) or not 2 <= width <= 19
            or num_bits % width or not np.isfinite(tolerance) or not 1e-12 <= tolerance <= 1e-4):
        raise ValueError('Require even N, a width 2..19 dividing N, and tolerance in [1e-12, 1e-4]')
    num_bits, width = int(num_bits), int(width)
    started = perf_counter()
    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f'{_CACHE_VERSION}_n{num_bits}_k{width}_tol{tolerance:.17g}.npz'
        if cache_path.is_file():
            axis, kernel, metadata = _load_cached_kernel(cache_path, num_bits, width, tolerance)
            metadata.update(cache_hit=True, elapsed_seconds=perf_counter()-started)
            axis.setflags(write=False)
            kernel.setflags(write=False)
            return dict(hd_axis=axis, kernel=kernel, diagnostics=metadata)

    half = num_bits//2
    distances = np.arange(half+1)
    axis = 2*distances
    kernel = np.zeros((half+1, half+1))
    kernel[0, 0] = 1
    remaining = np.ones(half+1, dtype=bool)
    remaining[0] = False
    maximum_correction = maximum_mass_error = maximum_bound = 0.0
    tiles = 0
    if width == 2:
        # A weight-preserving 2-bit S-box only swaps the two bits: the identity DDM.
        kernel = np.eye(half+1)
        remaining[:] = False

    # Compute groups of nearby rows ("tiles") around a tilted center until every row is done.
    while remaining.any():
        first = int(np.flatnonzero(remaining)[0])
        spread = np.sqrt(first*(1-first/half)/2)
        # q=1 has no support below the final row, so reserve it for that row.
        last_center = half if first == half else half-1
        center = min(last_center, max(first, int(round(first+1.5*spread))))
        log_mass = _input_log_mass(num_bits, center)
        rows = np.flatnonzero(remaining & (log_mass >= log_mass.max()+np.log(0.02)))
        if first not in rows:
            raise ArithmeticError('Tilt failed to cover the next input-HD row')
        raw, bound = _kernel_tile(num_bits, width, center, rows, tolerance)
        if not np.all(np.isfinite(raw)) or raw.min() < -tolerance:
            raise ArithmeticError('Fourier kernel has nonfinite or significantly negative probabilities')
        mass_error = float(np.abs(raw.sum(axis=1)-1).max())
        if mass_error > max(4*tolerance, 100*num_bits*np.finfo(float).eps):
            raise ArithmeticError(f'Fourier row-mass residual {mass_error:g} exceeds its numerical budget')
        cleaned = np.maximum(raw, 0)
        # A bijection preserves distinctness; each active box changes HD by at most its width.
        cleaned[:, 0] = 0
        for index, distance in enumerate(rows):
            cleaned[index, axis*width < 2*distance] = 0
            cleaned[index, axis > 2*distance*width] = 0
        cleaned /= cleaned.sum(axis=1)[:, None]
        correction = float(np.abs(cleaned-raw).sum(axis=1).max())
        if correction > max(8*tolerance, 200*num_bits*np.finfo(float).eps):
            raise ArithmeticError(f'Probability cleanup changes a row by {correction:g} in L1')
        maximum_correction = max(maximum_correction, correction)
        maximum_mass_error = max(maximum_mass_error, mass_error)
        maximum_bound = max(maximum_bound, float(bound))
        kernel[rows] = cleaned
        remaining[rows] = False
        tiles += 1

    expected_mean = one_round_ps_mean_hd(axis, num_bits=num_bits, width=width)
    mean_residual = float(np.abs(np.einsum('ij,j->i', kernel, axis)-expected_mean).max())
    if mean_residual > max(4*num_bits*tolerance, 1e-10):
        raise ArithmeticError(f'Kernel mean disagrees with the exact one-round mean by {mean_residual:g} bits')
    diagnostics = dict(version=_CACHE_VERSION, num_bits=num_bits, width=width, tolerance=float(tolerance),
                       tiles=tiles, fourier_truncation_l1_bound=maximum_bound,
                       max_raw_row_mass_error=maximum_mass_error,
                       max_row_correction_l1=maximum_correction, max_mean_residual_bits=mean_residual,
                       cache_hit=False, elapsed_seconds=perf_counter()-started)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_path.parent, prefix=f'.{cache_path.stem}.', suffix='.npz',
                                delete=False) as handle:
            temporary = Path(handle.name)
        try:
            np.savez_compressed(temporary, hd_axis=axis, kernel=kernel, metadata=json.dumps(diagnostics))
            temporary.replace(cache_path)
        finally:
            temporary.unlink(missing_ok=True)
    axis.setflags(write=False)
    kernel.setflags(write=False)
    return dict(hd_axis=axis, kernel=kernel, diagnostics=diagnostics)


# ----- Composition over rounds --------------------------------------------------------------

def kernel_probability_paths(kernels, round_widths, rounds):
    """r-round DDMs for each requested r, from one-round DDMs keyed by width.

    ``round_widths`` lists the width of each round in application order; the
    r-round DDM is K_(w_1) K_(w_2) ... K_(w_r).
    """
    widths, requested = tuple(round_widths), set(rounds)
    if (not requested or min(requested) < 1 or max(requested) > len(widths)
            or any(width not in kernels for width in widths)):
        raise ValueError('Require represented widths and requested rounds in 1..schedule length')
    result = {}
    prefix = None
    for round_index, width in enumerate(widths[:max(requested)], start=1):
        prefix = np.asarray(kernels[width]) if prefix is None else dgemm(1.0, prefix, kernels[width])
        if round_index in requested:
            if not np.all(np.isfinite(prefix)) or np.any(prefix < 0):
                raise ArithmeticError('Invalid probabilities in a prefix kernel')
            prefix.setflags(write=False)
            result[round_index] = prefix
    return result
