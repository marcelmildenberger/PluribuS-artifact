# PluribuS: A Framework for Non-Interactive Privacy-Preserving Record Linkage Schemes

This repository accompanies the paper **"PluribuS: A Framework for Non-Interactive Privacy Preserving Record Linkage Schemes"**.
It contains the PluribuS encoder, the construction of its Difference-Distribution Matrix (DDM), the experiment scripts and the notebook that creates the paper's figures.


## Project Overview

Non-interactive privacy-preserving record linkage (PPRL) lets data holders encode their records under shared secrets, so that a third party can link them without access to the underlying identifiers.
Almost all proposed encodings have been broken by re-identification attacks. Their privacy is assessed only empirically against known attacks, so it is unclear how to strengthen them once a new attack appears.

**PluribuS** is a framework for such encodings that adopts the round structure of block ciphers:

1. **Input.** Each record enters as a bit vector $x$: either an existing binary representation of the record, or a 540-bit binary MinHash sketch of its bigrams. The encoder appends the complement to get $[x, \bar{x}]$, so exactly half of the $n$ bits in every vector are ones. For the MinHash sketch, $n = 1080$.
2. **Rounds.** Each round applies a keyed bit permutation followed by a layer of keyed, weight-preserving S-boxes of width $b$. The S-box width and the round count are the two parameters of the scheme.

This structure makes the encoding analyzable.
The DDM of the full encoding, which maps input to output Hamming distances (HD), is the product of the DDMs of its S-box layers, and these are derived exactly.
From the DDM alone, without data or ground truth, follow the linkage threshold and two measures: which similar pairs remain linkable, and which dissimilar pairs become indistinguishable.
The round count thus trades linkage quality for privacy in predictable steps.

The experiments evaluate PluribuS against three re-identification attacks:

- the graph-matching attack (GMA) [`graphMatching`](graphMatching),
- the homomorphism-based graph-matching attack (H-GMA) [`BreakingBAD`](BreakingBAD),
- the neural pattern-mining attack NEPAL [`nepal`](nepal).

They also compare its linkage quality with the SAUL scheme on FakeName and Euro-CIS.

For the attacker models, the theoretical background and the results, see the paper.


## Repository Layout

| Path | Content |
|---|---|
| [`PluribuS.py`](PluribuS.py) | The PluribuS encoder (MinHash input, permutations, S-boxes, rounds) |
| [`pluribus_helpers/`](pluribus_helpers) | Configuration, dataset normalization, DDM construction, linkage and plotting helpers |
| [`pluribus_helpers/ddm.py`](pluribus_helpers/ddm.py) | Exact S-box laws and the one-round DDM by Fourier inversion |
| [`pluribus_helpers/ddm_recursion.py`](pluribus_helpers/ddm_recursion.py) | The one-round DDM by layered recursion (used for the runtime comparison) |
| [`pluribus_helpers/regions.py`](pluribus_helpers/regions.py) | Output threshold, linkable region and privacy region of a DDM |
| [`experiments/`](experiments) | One script per experiment, plus [`run_all.py`](experiments/run_all.py) |
| [`ddms/`](ddms) | Precomputed DDMs: one S-box (widths 1–10), one layer on the 1,080-bit MinHash input (feasible widths), and the MinHash initialization |
| [`notebooks/paper_figures.ipynb`](notebooks/paper_figures.ipynb) | Draws the paper's figures from the experiment results |
| [`datasets/`](datasets) | The FakeName datasets (compressed) and the attack dataset |
| `graphMatching/`, `nepal/`, `BreakingBAD/` | The attacks and the SAUL encoder, as Git submodules |


## Getting Started

The code needs Python 3.11 and runs on Linux and macOS. The attacks need PyTorch. A CUDA GPU is optional but strongly recommended for NEPAL and the linkage experiments.

Download the repository from [https://anonymous.4open.science/r/PluribuS-artifact-3F03/](https://anonymous.4open.science/r/PluribuS-artifact-3F03/) (the download includes the submodules) and unpack it into a folder `PluribuS`.

```bash
cd PluribuS

conda create -n pluribus python=3.11
conda activate pluribus
pip install -r requirements.txt

python experiments/prepare.py
```

[`prepare.py`](experiments/prepare.py) checks out the submodules (if the clone was not recursive) and extracts the FakeName datasets to `datasets/matching_eval/`. It can be rerun safely.

If `pip` installs a PyTorch build that does not match your CUDA driver, install the matching build first (see [pytorch.org](https://pytorch.org/get-started/locally/)).


## Using the Encoder

```python
import numpy as np
from PluribuS import PluribuSEncoder
from pluribus_helpers import PluribuSConfig

encoder = PluribuSEncoder(key="shared secret", config=PluribuSConfig(sbox_width=3, rounds=8))
encoded_records = encoder.encode_dataset(["johnsmith1985", "jonsmith1985", "marydoe1970"])  # (3, 1080) booleans

hd = lambda i, j: np.count_nonzero(encoded_records[i] != encoded_records[j])
print(hd(0, 1), hd(0, 2))  # 478 544
```

Records are matched by the Hamming distance of their encodings. For $b=3$, the output threshold that the DDM gives is HD $\le 510$ at $r=8$ and HD $\le 560$ at $r=12$.
The DDM of a configuration comes from [`pluribus_helpers.ddm`](pluribus_helpers/ddm.py):

```python
from pluribus_helpers.ddm import balanced_ps_kernel, jaccard_similarity_grid, minhash_jaccard_similarity_pmf

kernel = balanced_ps_kernel(1080, 3, cache_dir="outputs/ddm_cache")["kernel"]  # one round, about a minute
ddm = minhash_jaccard_similarity_pmf(jaccard_similarity_grid()) @ np.linalg.matrix_power(kernel, 8)
# ddm[i, h]: probability of output HD 2h for plaintexts at Jaccard similarity 1 - i/1000
```


Precomputed DDMs for all S-box widths up to 10 are in [`ddms/`](ddms), with a description of their layout.


## Datasets

| Dataset | Used for | Included |
|---|---|---|
| `datasets/security_gma_hgma/fakename_eng_intra.tsv` | The attacks: 1,000 English FakeName records | yes |
| FakeName (`datasets/fakename.tar.xz`) | Linkage: 100,000 records per side. English, French and German. 0–100% of records with errors, in steps of 5 | yes, extracted by `prepare.py` |
| Euro-CIS | Linkage: 26,625 census records against 10–100% of the 24,613 CIS records | no |

The FakeName records are based on identities from the [Fake Name Generator](https://www.fakenamegenerator.com) and are licensed under the GPLv3, as in [BreakingBAD](BreakingBAD).

**Euro-CIS** is not included, as its licensing is unclear. It is the synthetic census and CIS data of the European Commission, available via [this archive link](https://web.archive.org/web/20221116153814/https://ec.europa.eu/eurostat/cros/content/job-training).
To include it, prepare two tab-separated files with a header row and the columns `PERNAME1 PERNAME2 ENUMCAP ENUMPC birthday uid` in this order:

- `euro_ground_truth_prepro_fullatt.tsv`: the census, 26,625 records.
- `db2/euro_cis_prepro_fullatt.tsv`: the CIS, 24,613 records.

In both files, `birthday` is `day-month-year` (e.g. `1-6-1960`), and `uid` identifies the person, so that matching records share it.
Place both files under `datasets/matching_eval/`, or set `PLURIBUS_EURO_DIR` to the folder that contains them.
Without them, the linkage experiments run on FakeName only.


## Reproducing the Paper

A single script runs every experiment in order and then draws the figures:

```bash
python experiments/run_all.py
```

| Step | Script | Results | Paper |
|---|---|---|---|
| `prepare` | [`prepare.py`](experiments/prepare.py) | submodules, `datasets/matching_eval/` | – |
| `ddm-construction` | [`run_ddm_construction.py`](experiments/run_ddm_construction.py) | `outputs/ddm_construction/` | DDM construction time |
| `attacks` | [`run_attack_sweep.py`](experiments/run_attack_sweep.py) | `outputs/pluribus_key_sweep/`, `outputs/saul_key_sweep/` | GMA, H-GMA and NEPAL results. choice of the round count |
| `saul-linkage` | [`run_saul_linkage.py`](experiments/run_saul_linkage.py) | `outputs/saul_linkage/` | Linkage quality |
| `pluribus-linkage` | [`run_pluribus_linkage.py`](experiments/run_pluribus_linkage.py) | `outputs/pluribus_linkage/` | Linkage quality |
| `figures` | [`paper_figures.ipynb`](notebooks/paper_figures.ipynb) | `outputs/figures/` | All figures |

Every step resumes where it stopped: rerunning the script skips finished work.
Some options:

```bash
python experiments/run_all.py --dry-run          # print the commands only
python experiments/run_all.py --only attacks     # one step (several may be given)
python experiments/run_all.py --skip attacks     # all but one step
python experiments/run_all.py --smoke            # a quick check of the setup (no attacks, no figures)
python experiments/run_all.py --keep-going       # continue after a failed step
```

Each script can also be run on its own. `--help` lists its options.

**Attacks.** [`run_attack_sweep.py`](experiments/run_attack_sweep.py) runs GMA, H-GMA and NEPAL with five keys:

- on PluribuS with S-box widths $b \in \{3,4,5,6,8,9\}$ and $r = 0,\dots,16$ rounds.
- on SAUL with $k = 1,\dots,10$ hash functions.

The configurations of the attacks are fixed in [`run_gma.py`](experiments/run_gma.py), [`run_hgma.py`](experiments/run_hgma.py) and [`run_nepal.py`](experiments/run_nepal.py) as used in the paper. For their meaning, see the READMEs of [graphMatching](graphMatching), [BreakingBAD](BreakingBAD) and [NEPAL](nepal).
A single key or attack can be run with `--key-index` and `--attack`, for example to spread the sweep over several machines that share `outputs/`.

**Linkage.** Both schemes link with unique mutual-best matches. PluribuS uses the output threshold from its DDM. SAUL is reported with and without its encoded-Dice cutoff of 0.85.
By default, the scripts run the configurations selected in the paper: SAUL $k \in \{4, 6\}$ and PluribuS $b=3$ with $r \in \{8, 12\}$.

**Hardware.** The paper's results were produced on an Ubuntu VM with 16 vCPUs and an NVIDIA RTX PRO 6000 GPU. The attack sweep takes by far the longest.
For the DDM construction on 16 threads, the Fourier inversion takes about one minute per S-box width, the layered recursion 25 to 45 minutes.


## Figures

[`notebooks/paper_figures.ipynb`](notebooks/paper_figures.ipynb) draws every figure of the paper and saves it as PDF under `outputs/figures/`.
It has five parts:

1. Local S-box and whole-vector DDMs, compared with measurements, and the linkable and privacy regions over the rounds. These need no experiment results. the notebook computes and caches them on first use.
2. The DDM construction time, from `outputs/ddm_construction/`.
3. The attack results and the selected parameters, from the key sweeps.
4. The final DDMs of the selected round counts.
5. The linkage comparison of SAUL and PluribuS.

Parts whose results are missing are skipped. Without attack results, the notebook uses the parameters selected in the paper.
To read results from another folder, set `PLURIBUS_OUTPUTS` before starting Jupyter.

```bash
jupyter notebook notebooks/paper_figures.ipynb
```


## Citation

If you use this repository, please cite the paper:

(TBD)


## License

This code is licensed under [GPLv3](LICENSE.txt).
The FakeName datasets and the attack implementations in the submodules are licensed under the GPLv3 as well.
