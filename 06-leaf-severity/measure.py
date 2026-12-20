"""Estimate disease severity for leaf photos.

    python measure.py leaf.jpg               # prints the damaged share, writes leaf_severity.png
    python measure.py photos/ --out results  # a whole folder -> results/severity.csv + overlays
"""
import argparse, csv
from pathlib import Path
import cv2
from severity import overlay, severity

ap = argparse.ArgumentParser()
ap.add_argument("path", type=Path)
ap.add_argument("--out", type=Path, default=Path("."))
a = ap.parse_args()
files = sorted(p for p in a.path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if a.path.is_dir() else [a.path]
a.out.mkdir(parents=True, exist_ok=True)
rows = []
for f in files:
    img = cv2.imread(str(f))
    s = max(img.shape[:2]) / 256
    small = cv2.resize(img, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) if s > 1 else img  # tuned at ~128-256 px
    sev, leaf, dmg = severity(small)
    cv2.imwrite(str(a.out / f"{f.stem}_severity.png"), overlay(small, leaf, dmg))
    rows.append((f.name, round(sev * 100, 1)))
    print(f"{f.name:30} {sev:6.1%} of the leaf damaged")
if len(rows) > 1:
    with open(a.out / "severity.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("file", "damaged_%")] + rows)
