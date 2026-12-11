"""Linkable and privacy regions of a DDM, and the output threshold for linkage.

Rows of a channel (DDM) are ordered from the most to the least similar input;
the last rows describe dissimilar pairs, and one *reference row* (Jaccard 0 for
MinHash) is the output law of unrelated pairs.

* A row is *linkable* when its median output HD lies below the
  ``UNRELATED_QUANTILE`` quantile of the reference row. The linkable region is
  the longest run of linkable rows starting at the most similar input; its
  coverage is the share of similar (match) rows inside it.
* A row is *private* when its TV distance to the reference row is at most
  ``SECURITY_TV_TOLERANCE``. The privacy region is the longest run of private
  rows ending at the least similar input (at least two rows); its coverage is
  the share of dissimilar (nonmatch) rows inside it.
* The output threshold tau_LNKout is the smallest output HD at which every
  match row accepts at least ``MIN_MATCH_ACCEPTANCE`` of its pairs.
"""

import numpy as np


MIN_MATCH_ACCEPTANCE = 0.99
UNRELATED_QUANTILE = 0.01
SECURITY_TV_TOLERANCE = 0.05


def acceptance_cdf(channel):
    """Per row, the probability that the output HD is at most each column's HD."""
    cdf = np.minimum(np.asarray(channel).cumsum(axis=1), 1.0)
    cdf[:, -1] = 1.0  # Rows are stochastic up to roundoff.
    return cdf


def match_acceptance_cutoff(match_cdf, hd_axis, *, min_match_accept=MIN_MATCH_ACCEPTANCE):
    """Smallest output HD at which every match row reaches the acceptance target.

    ``match_cdf`` holds the acceptance CDFs of the match rows. Returns the
    cutoff HD, its column and the worst match acceptance there.
    """
    worst = np.asarray(match_cdf).min(axis=0)
    column = int(np.searchsorted(worst, min_match_accept, side='left'))
    return int(hd_axis[column]), column, float(worst[column])


def _median_columns(channel, reference):
    channel = np.asarray(channel, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if channel.ndim != 2 or reference.shape != channel.shape[1:]:
        raise ValueError('The reference law must have one entry per output distance of the channel.')
    cdf = np.cumsum(channel, axis=1)
    medians = np.argmax(cdf >= 0.5 * cdf[:, -1:], axis=1)
    return medians, np.cumsum(reference)


def linkable_prefix_rows(channel, reference, *, quantile=UNRELATED_QUANTILE):
    """Number of leading rows whose median output HD lies below the reference quantile."""
    medians, reference_cdf = _median_columns(channel, reference)
    linkable = reference_cdf[medians] <= quantile * reference_cdf[-1]
    failing = np.flatnonzero(~linkable)
    return int(failing[0]) if failing.size else len(linkable)


def linkable_match_coverage(prefix_rows, match):
    """Share of the match rows inside the linkable region."""
    match = np.asarray(match, dtype=bool)
    return float(np.count_nonzero(match[:prefix_rows]) / np.count_nonzero(match))


def unrelated_tv(channel, reference):
    """TV distance of every row to the reference row."""
    return 0.5 * np.abs(np.asarray(channel, dtype=float) - np.asarray(reference, dtype=float)).sum(axis=1)


def hidden_suffix_start(channel, reference, *, tolerance=SECURITY_TV_TOLERANCE, min_rows=2):
    """First row of the privacy region, or None if it would have fewer than ``min_rows`` rows."""
    hidden = unrelated_tv(channel, reference) <= tolerance
    exposed = np.flatnonzero(~hidden)
    start = int(exposed[-1]) + 1 if exposed.size else 0
    return start if len(hidden) - start >= min_rows else None


def security_region_coverage(suffix_start, nonmatch):
    """Share of nonmatch rows inside the privacy region (zero without a region)."""
    nonmatch = np.asarray(nonmatch, dtype=bool)
    if suffix_start is None:
        return 0.0
    return float(np.count_nonzero(nonmatch[suffix_start:]) / np.count_nonzero(nonmatch))


def channel_regions(channel, match, reference_row):
    """All region quantities of one channel.

    ``match`` marks the similar rows, which must form a prefix of the rows.
    Returns a dict with the output cutoff, the per-row acceptance at that
    cutoff, the linkable region and the privacy region.
    """
    channel = np.asarray(channel)
    match = np.asarray(match, dtype=bool)
    first_nonmatch = int(match.sum())
    if not (match[:first_nonmatch].all() and not match[first_nonmatch:].any()):
        raise ValueError('Match rows must precede the nonmatch rows')
    hd_axis = np.arange(0, 2 * (channel.shape[1] - 1) + 1, 2)
    cdf = acceptance_cdf(channel)
    cutoff, column, _ = match_acceptance_cutoff(cdf[match], hd_axis)
    acceptance = cdf[:, column]
    reference = channel[reference_row]
    linkable_rows = linkable_prefix_rows(channel, reference)
    start = hidden_suffix_start(channel, reference)
    return dict(
        output_cutoff=cutoff, acceptance=acceptance,
        linkable_rows=linkable_rows,
        linkable_match_coverage=linkable_match_coverage(linkable_rows, match),
        security_start_index=start,
        security_coverage=security_region_coverage(start, ~match),
        security_unrelated_tv=float(unrelated_tv(channel[start:], reference).max()) if start is not None else np.nan,
    )
