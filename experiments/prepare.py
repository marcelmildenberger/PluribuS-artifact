#!/usr/bin/env python3
"""Prepare the repository for the experiments.

1. Check out the attack submodules (graphMatching, nepal, BreakingBAD).
2. Extract the FakeName datasets into datasets/matching_eval/.

Every step is skipped when it is already done, so the script can be rerun.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMODULES = ("graphMatching", "nepal", "BreakingBAD")
ARCHIVE = ROOT / "datasets/fakename.tar.xz"
EXTRACTED_MARKER = ROOT / "datasets/matching_eval/db2/fakename_ger_err_100.tsv"


def git(*args, cwd=ROOT, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True)


def prepare_submodules():
    missing = [name for name in SUBMODULES
               if not (ROOT / name).is_dir() or not any((ROOT / name).iterdir())]
    if missing:
        if not (ROOT / ".git").exists():
            sys.exit(f"Submodules {', '.join(missing)} are missing and this is not a git checkout. "
                     "Clone the repository with --recurse-submodules or add them by hand (see README).")
        print("Checking out the submodules ...", flush=True)
        git("submodule", "update", "--init", "--recursive")
    else:
        print("Submodules are present.")


def extract_datasets():
    if EXTRACTED_MARKER.is_file():
        print("FakeName datasets are already extracted.")
        return
    print("Extracting the FakeName datasets (about 470 MB) ...", flush=True)
    with tarfile.open(ARCHIVE) as archive:
        if hasattr(tarfile, "data_filter"):
            archive.extractall(ROOT / "datasets", filter="data")
        else:  # Python < 3.11.4
            archive.extractall(ROOT / "datasets")
    print(f"FakeName datasets are in {EXTRACTED_MARKER.parents[1].relative_to(ROOT)}/.")


def main():
    prepare_submodules()
    extract_datasets()
    euro = ROOT / "datasets/matching_eval/euro_ground_truth_prepro_fullatt.tsv"
    if not euro.is_file():
        print("Note: the Euro-CIS files are not included; the Euro-CIS linkage needs them (see README).")


if __name__ == "__main__":
    main()
