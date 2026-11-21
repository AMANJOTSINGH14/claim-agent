"""Copy the blank ground-truth sheets into private/ground_truth/ (git-ignored). Never overwrites a filled sheet.

  python scripts/init_ground_truth.py [--dest private/ground_truth]
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--dest", default=str(ROOT / "private" / "ground_truth"))
dest = Path(ap.parse_args().dest)
dest.mkdir(parents=True, exist_ok=True)
for src in sorted((ROOT / "evaluation" / "templates").glob("*.csv")):
    out = dest / src.name
    if out.exists():
        print(f"kept   {out} (already exists)")
    else:
        shutil.copy(src, out)
        print(f"copied {out}")
print("Fill these in by hand (see docs/evaluation.md). The app never reads this folder; only app/evaluate.py does.")
