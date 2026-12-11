#!/usr/bin/env python3
"""Export the DDMs in ddms/ (see ddms/README.md).

* sbox_ddms.npz: restricted DDM of one S-box for widths 1-10
* minhash_n1080_layer_bXX.npz: one-round DDM of a full S-box layer on the
  1,080-bit MinHash input, for every width 1-10 that divides 1,080
* minhash_n1080_initialization.npz: plaintext Jaccard similarity -> HD of the
  complemented 1,080-bit MinHash sketch

    python experiments/export_ddms.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pluribus_helpers.config import MINHASH_SKETCH_BITS  # noqa: E402
from pluribus_helpers.ddm import (  # noqa: E402
    balanced_ps_kernel, jaccard_similarity_grid, minhash_jaccard_similarity_pmf, weight_pair_output_pmf,
)

WIDTHS = range(1, 11)
NUM_BITS = 2 * MINHASH_SKETCH_BITS


def sbox_ddm(width: int) -> np.ndarray:
    """D[w, w', i, j]: P(output HD j | input HD i, input weights w and w'); impossible combinations are 0."""
    ddm = np.zeros((width + 1,) * 4)
    for w in range(width + 1):
        for w2 in range(width + 1):
            for i in range(abs(w - w2), min(w + w2, 2 * width - w - w2) + 1, 2):
                if i == 0:
                    ddm[w, w2, 0] = weight_pair_output_pmf(width, w, w2, True)
                elif not (w == w2 and w in (0, width)):  # A singleton weight class has no distinct pair.
                    ddm[w, w2, i] = weight_pair_output_pmf(width, w, w2, False)
    return ddm


def layer_ddm(width: int, cache_dir: Path) -> np.ndarray:
    """One-round DDM on balanced N-bit vectors; rows and columns are the HDs 0, 2, ..., N."""
    if width == 1:  # A weight-preserving 1-bit S-box is the identity, so the round preserves every HD.
        return np.eye(NUM_BITS // 2 + 1)
    return balanced_ps_kernel(NUM_BITS, width, cache_dir=cache_dir)["kernel"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ddms")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/ddm_cache")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(args.output_dir / "sbox_ddms.npz", **{f"b{width}": sbox_ddm(width) for width in WIDTHS})
    print("sbox_ddms.npz")

    hd_axis = np.arange(0, NUM_BITS + 1, 2)
    for width in WIDTHS:
        if NUM_BITS % width:
            print(f"b={width}: skipped, {NUM_BITS} bits cannot be split into width-{width} S-boxes")
            continue
        name = f"minhash_n{NUM_BITS}_layer_b{width:02d}.npz"
        np.savez_compressed(args.output_dir / name, hd_axis=hd_axis, ddm=layer_ddm(width, args.cache_dir))
        print(name, flush=True)

    jaccard = jaccard_similarity_grid()
    np.savez_compressed(args.output_dir / f"minhash_n{NUM_BITS}_initialization.npz", jaccard=jaccard,
                        hd_axis=hd_axis, ddm=minhash_jaccard_similarity_pmf(jaccard))
    print(f"minhash_n{NUM_BITS}_initialization.npz")


if __name__ == "__main__":
    main()
