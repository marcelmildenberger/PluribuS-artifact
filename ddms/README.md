# Precomputed DDMs

Difference-Distribution Matrices (DDMs) of PluribuS, as NumPy `.npz` files (load with `np.load`).
They are produced by [`experiments/export_ddms.py`](../experiments/export_ddms.py).

| File | Content | Arrays |
|---|---|---|
| `sbox_ddms.npz` | Restricted DDM of one S-box (Eq. local-law of the paper) for widths $b=1,\dots,10$ | `b1`, …, `b10` |
| `minhash_n1080_layer_bXX.npz` | One-round DDM of a full S-box layer of width $b$ on the 1,080-bit MinHash input | `hd_axis`, `ddm` |
| `minhash_n1080_initialization.npz` | Plaintext Jaccard similarity → HD of the complemented 1,080-bit MinHash sketch | `jaccard`, `hd_axis`, `ddm` |

**One S-box.** `b{b}` has shape `(b+1, b+1, b+1, b+1)`. Entry `[w, w', i, j]` is the probability that a uniformly
random weight-preserving S-box of width $b$ maps two inputs with Hamming weights $w$ and $w'$ at Hamming distance
$i$ to outputs at Hamming distance $j$. Impossible combinations of $(w, w', i)$ have an all-zero row.

**One layer.** Rows and columns follow `hd_axis` $= 0, 2, \dots, 1080$: entry `[r, c]` is the probability that one
round (keyed bit permutation, then width-$b$ S-boxes) maps two balanced inputs at HD `hd_axis[r]` to outputs at HD
`hd_axis[c]`. Widths 1 and 2 give the identity. There is no file for $b=7$, as 1,080 is not a multiple of 7.
The layers for $b \ge 3$ are computed by Fourier inversion with a row-wise $\ell^1$ error below $10^{-10}$.

**MinHash initialization.** Row $k$ is the HD law of the complemented sketches $[x, \bar{x}]$ of two records with
Jaccard similarity `jaccard[k]` $= 1 - k/1000$, over `hd_axis`.

The DDM of $r$ rounds of width $b$ for MinHash input is the initialization followed by $r$ layers:

```python
import numpy as np

init = np.load("ddms/minhash_n1080_initialization.npz")
layer = np.load("ddms/minhash_n1080_layer_b03.npz")["ddm"]
ddm = init["ddm"]
for _ in range(8):
    ddm = ddm @ layer
# ddm[k, c]: probability of output HD init["hd_axis"][c] for plaintexts at Jaccard similarity init["jaccard"][k]
```
