#!/usr/bin/env python3
"""Run every experiment of the paper in order, then build the figures.

Steps (all resumable; a rerun skips finished work):

  prepare           check out the submodules, extract the FakeName data
  ddm-construction  time the one-round DDM constructions            -> outputs/ddm_construction/
  attacks           GMA, H-GMA and NEPAL on PluribuS and SAUL, 5 keys -> outputs/{pluribus,saul}_key_sweep/
  saul-linkage      SAUL k=4, 6 on FakeName and Euro-CIS             -> outputs/saul_linkage/
  pluribus-linkage  PluribuS b=3, r=8, 12 on FakeName and Euro-CIS   -> outputs/pluribus_linkage/
  figures           execute notebooks/paper_figures.ipynb            -> outputs/figures/

Without the Euro-CIS files the linkage steps run FakeName only.

    python experiments/run_all.py                       # everything
    python experiments/run_all.py --only attacks        # one step
    python experiments/run_all.py --smoke               # quick check of the setup (no attacks, no figures)
"""

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
STEPS = ("prepare", "ddm-construction", "attacks", "saul-linkage", "pluribus-linkage", "figures")


def euro_available(euro_dir: Path) -> bool:
    return all((euro_dir / name).is_file() for name in
               ("euro_ground_truth_prepro_fullatt.tsv", "db2/euro_cis_prepro_fullatt.tsv"))


def commands(args):
    python = [sys.executable, "-u"]
    euro_dir = Path(os.environ.get("PLURIBUS_EURO_DIR") or ROOT / "datasets/matching_eval")
    linkage = ["--suite", "all" if euro_available(euro_dir) else "fakename"]
    if args.smoke:
        linkage += ["--smoke"]
    if args.device:
        linkage += ["--device", args.device]
    ddm = ["--widths", "2", "3", "--series", "minhash-fourier", "onehot-fourier", "--output-dir", str(ROOT / "outputs/ddm_construction_smoke")] if args.smoke else []
    notebook = ROOT / "notebooks/paper_figures.ipynb"
    return {
        "prepare": [python + [str(EXPERIMENTS / "prepare.py")]],
        "ddm-construction": [python + [str(EXPERIMENTS / "run_ddm_construction.py"), *ddm]],
        "attacks": [python + [str(EXPERIMENTS / "run_attack_sweep.py")]],
        "saul-linkage": [python + [str(EXPERIMENTS / "run_saul_linkage.py"), *linkage]],
        "pluribus-linkage": [python + [str(EXPERIMENTS / "run_pluribus_linkage.py"), *linkage]],
        "figures": [[sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                     "--ExecutePreprocessor.timeout=-1", "--output-dir", str(ROOT / "outputs/figures"),
                     str(notebook)]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=STEPS, help="run only these steps")
    parser.add_argument("--skip", nargs="+", choices=STEPS, default=[], help="skip these steps")
    parser.add_argument("--smoke", action="store_true",
                        help="quick check: small linkage samples, Fourier DDMs of widths 2-3, "
                             "and no attacks or figures unless named in --only")
    parser.add_argument("--device", help="linkage scoring device: auto, cpu, cuda or cuda:N")
    parser.add_argument("--keep-going", action="store_true", help="continue with the next step after a failure")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args()

    if not euro_available(Path(os.environ.get("PLURIBUS_EURO_DIR") or ROOT / "datasets/matching_eval")):
        print("Euro-CIS files not found: the linkage steps run FakeName only (see README, 'Euro-CIS').")
    default = [step for step in STEPS if not (args.smoke and step in ("attacks", "figures"))]
    selected = [step for step in (args.only or default) if step not in args.skip]
    failed = []
    for step in selected:
        if step == "figures" and importlib.util.find_spec("nbconvert") is None and not args.dry_run:
            print("[SKIPPED] figures: Jupyter is not installed (pip install notebook)")
            continue
        for command in commands(args)[step]:
            print(f"[{step}] {' '.join(command)}", flush=True)
            if args.dry_run:
                continue
            if subprocess.run(command, cwd=ROOT).returncode != 0:
                failed.append(step)
                print(f"[FAILED] {step}", flush=True)
                if not args.keep_going:
                    return 1
    if failed:
        print(f"Failed steps: {', '.join(failed)}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
