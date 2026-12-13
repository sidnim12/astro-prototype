"""Build teamID_R4.zip in the layout the brief asks for:

    README.md, .gitignore, submission/ (scored files), FULL_CODE/ (all code, no data, no outputs)

    python package_submission.py --team TEAMID [--output outputs/rt04_plus] [--dist dist]

FULL_CODE holds every file git tracks or would track (so .gitignore is respected), minus data/ and outputs/.
The submission files are checked with the official format rules first; the zip is not built if any fail.
"""
import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from zenith.scoring import check_submission

ROOT = Path(__file__).resolve().parent
SKIP = ("data/", "outputs/", "models/", "dist/", ".venv/")
GITIGNORE = "data/\nmodels/\n.env\n.venv/\nnode_modules/\n__pycache__/\n*.pyc\noutputs/\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="teamID")
    ap.add_argument("--output", default="outputs/rt04_plus")
    ap.add_argument("--data", default="data/rt04", help="only to read the new SKU ids for the format check")
    ap.add_argument("--dist", default="dist")
    args = ap.parse_args()

    sub_src = ROOT / args.output / "submission"
    pred = pd.read_csv(sub_src / "R4_predictions.csv", dtype={"sku_id": str})
    ids = pd.read_csv(ROOT / args.data / "new_skus.csv", dtype={"sku_id": str}).sku_id.tolist()
    problems = check_submission(pred, ids)
    if problems:
        raise SystemExit("Not packaging, R4_predictions.csv fails: " + "; ".join(problems))

    stage = ROOT / args.dist / f"{args.team}_R4"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "submission").mkdir(parents=True)
    for f in sub_src.glob("*.csv"):
        shutil.copy2(f, stage / "submission" / f.name)
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split("\n")
    code = [f for f in files if f and not f.startswith(SKIP) and (ROOT / f).is_file() and f != "SUBMISSION_README.md"]
    for f in code:
        dst = stage / "FULL_CODE" / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    gen = ROOT.parent / "data" / "make_data.py"                       # our synthetic data generator (code, not data)
    if gen.exists():
        (stage / "FULL_CODE" / "data_generator").mkdir(exist_ok=True)
        shutil.copy2(gen, stage / "FULL_CODE" / "data_generator" / "make_data.py")
    shutil.copy2(ROOT / "SUBMISSION_README.md", stage / "README.md")
    (stage / ".gitignore").write_text(GITIGNORE, encoding="utf-8")

    zpath = ROOT / args.dist / f"{args.team}_R4.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage).as_posix())
    top = sorted({p.name for p in stage.iterdir()})
    print(f"{zpath}: {len(code)} code files, submission {sorted(p.name for p in (stage / 'submission').iterdir())}, top level {top}")


if __name__ == "__main__":
    main()
