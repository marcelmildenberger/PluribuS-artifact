"""Settings shared by the attack runners (GMA, H-GMA, NEPAL) for both schemes.

All attacks use the same 1,000 English FakeName records (name, surname, city).
PluribuS is attacked with MinHash input, S-box widths 3, 4, 5, 6, 8, 9 and
0-16 rounds; SAUL (1,024 bits, BreakingBAD artifact) with hash counts 1-10.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMES = {"pluribus": "PluribuS", "saul": "SAUL"}
ATTACK_DATA = "./datasets/security_gma_hgma/fakename_eng_intra.tsv"
QID_COLUMNS = ("name", "surname", "city")
RECORD_ID_COLUMN = "id"
PLURIBUS_WIDTHS = (3, 4, 5, 6, 8, 9)
PLURIBUS_ROUNDS = tuple(range(17))
SAUL_HASH_COUNTS = tuple(range(1, 11))
SAUL_OUTPUT_BITS = 1024
DEFAULT_KEY = "SuperSecretSalt1337"


def parse_attack_arguments(attack: str, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scheme", choices=SCHEMES, required=True)
    parser.add_argument("--key", default=DEFAULT_KEY, help="encoding key (PluribuS) or secret (SAUL)")
    parser.add_argument("--output-dir", type=Path,
                        help=f"results root (default: outputs/<scheme>_{attack}); each run gets a timestamped folder")
    parser.add_argument("--resume", action="store_true",
                        help="continue the newest run folder under the results root, skipping finished settings")
    parser.add_argument("--widths", type=int, nargs="+", default=PLURIBUS_WIDTHS, help="PluribuS S-box widths")
    parser.add_argument("--rounds", type=int, nargs="+", default=PLURIBUS_ROUNDS, help="PluribuS round counts")
    parser.add_argument("--hash-counts", type=int, nargs="+", default=SAUL_HASH_COUNTS, help="SAUL hash counts k")
    args = parser.parse_args()
    if args.resume:
        os.environ["PLURIBUS_RESUME_SWEEP"] = "1"
    if args.output_dir is None:
        args.output_dir = ROOT / "outputs" / f"{args.scheme}_{attack}"
    # The attack code resolves the dataset and its caches relative to the repository root.
    os.chdir(ROOT)
    return args


def attack_settings(args) -> list[dict]:
    """The encoding settings of the sweep, in run order."""
    if args.scheme == "pluribus":
        return [{"sbox_width": width, "rounds": rounds}
                for width in dict.fromkeys(args.widths) for rounds in dict.fromkeys(args.rounds)]
    return [{"num_hash_func": k} for k in dict.fromkeys(args.hash_counts)]


def setting_label(setting: dict) -> str:
    if "num_hash_func" in setting:
        return f"saul_k{setting['num_hash_func']}"
    return f"sbox_{setting['sbox_width']}_rounds_{setting['rounds']}"


def load_attack_records():
    """The attack population as an AdaptedDataset, its DataFrame and its bigram incidence matrix."""
    import pandas as pd

    from pluribus_helpers.dataset import DatasetAdapter, DatasetSpec

    frame = pd.read_csv(ATTACK_DATA, sep="\t", dtype=str, keep_default_na=False)
    plain = DatasetAdapter(DatasetSpec(QID_COLUMNS, RECORD_ID_COLUMN)).adapt(frame)
    return plain, frame


def attack_workers(preferred: int = 16) -> int:
    """CPU threads for encoding and H-GMA: the paper used 16, fewer on smaller machines."""
    return max(1, min(preferred, os.cpu_count() or 1))


def encode(scheme: str, key: str, setting: dict, plain, workers: int):
    """Encode the attack population under one setting; returns a boolean matrix (records x bits)."""
    import numpy as np

    if scheme == "pluribus":
        from PluribuS import PluribuSEncoder
        from pluribus_helpers.config import PluribuSConfig

        config = PluribuSConfig(input_mode="minhash", sbox_width=setting["sbox_width"], rounds=setting["rounds"])
        return PluribuSEncoder(key=key, config=config, dataset_workers=workers).encode_adapted_dataset(plain)

    from BreakingBAD.encoders.saul_encoder import SaulEncoder
    from pluribus_helpers.config import ALPHABET, CANONICAL_NUM_BITS, CANONICAL_Q

    encoder = SaulEncoder(secret=key, ngram_size=CANONICAL_Q, mh_length=SAUL_OUTPUT_BITS,
                          num_hash_func=setting["num_hash_func"], workers=workers, charset=ALPHABET)
    if encoder.universe_ngram_count != CANONICAL_NUM_BITS:
        raise ValueError("SAUL's bigram universe must match the canonical alphabet")
    # SAUL's universe is product(ALPHABET, repeat=2) plus one unknown-bigram column that stays unset.
    plain_matrix, _ = plain.plain_matrix()
    inputs = np.zeros((len(plain_matrix), CANONICAL_NUM_BITS + 1), dtype=bool)
    inputs[:, :-1] = plain_matrix
    return encoder.encode(inputs, pass_oh=True)
