"""Run the published checks and compare regenerated files with the supplied outputs.

Usage: python verify_all.py [--cache PATH]. Requires Python 3.11+, NumPy and pandas.
Missing official SQuAD / English XQuAD files are downloaded to the cache.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUTS = ("absolute_scores.csv", "absolute_scores.tex",
           "ceiling_xquad_tr.csv", "split_overlap.csv")
STEPS = ("check_results.py", "make_tables.py", "check_ceiling.py", "check_overlap.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "downloaded_splits",
                        help="Folder with the SQuAD train/dev JSON files and xquad.en.json.")
    parser.add_argument("--output", type=Path, default=ROOT / "verified_outputs",
                        help="Destination for the four reproduced outputs.")
    args = parser.parse_args()
    if args.output.resolve() == ROOT:
        parser.error("Choose an output folder separate from the input files.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    with TemporaryDirectory() as tempdir:
        tmp = Path(tempdir)
        for f in ROOT.iterdir():
            if f.is_file() and f.name not in OUTPUTS and (f.name in STEPS or
                    f.name.endswith((".csv", ".csv.gz"))):
                shutil.copyfile(f, tmp / f.name)
        for step in STEPS:
            cmd = [sys.executable, str(tmp / step)]
            if step == "check_overlap.py":
                cmd.extend(["--cache", str(args.cache.resolve())])
            subprocess.run(cmd, cwd=tmp, env=env, check=True)
        for out in OUTPUTS:
            if out.endswith(".tex"):
                if (tmp / out).read_text(encoding="utf-8") != (ROOT / out).read_text(encoding="utf-8"):
                    raise ValueError("Reproduced LaTeX table differs from the copy supplied.")
            else:
                pd.testing.assert_frame_equal(
                    pd.read_csv(tmp / out), pd.read_csv(ROOT / out),
                    check_exact=False, atol=1e-8, rtol=0
                )
        args.output.mkdir(parents=True, exist_ok=True)
        for out in OUTPUTS:
            shutil.copyfile(tmp / out, args.output / out)
    print("All verification steps passed. Reproduced files in", args.output)


if __name__ == "__main__":
    main()
