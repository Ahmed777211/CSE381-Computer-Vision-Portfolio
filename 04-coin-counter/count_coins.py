"""Count Egyptian coins in a photo and add up their value.

    python count_coins.py data/6x1egp_3x50pt.jpeg          # one photo
    python count_coins.py data --evaluate                   # whole folder, checked against file names
    python count_coins.py data --copper-value 1.0           # value of the copper coin in EGP (it is a 1 EGP coin)

File names carry the ground truth for --evaluate, e.g. 4x1egp_2x1np_1x50pt.jpeg
means 4 x 1 EGP, 2 x copper ("np"), 1 x 50 piastres.
Annotated images go to --out (default: results/).
"""
import argparse
import re
from pathlib import Path

import cv2

from coins import annotate, count

NAMES = {"1egp": "1 EGP", "50pt": "50 pt", "1np": "copper"}


def truth_from_name(name):
    t = {"1 EGP": 0, "50 pt": 0, "copper": 0}
    for n, k in re.findall(r"(\d+)x(1egp|50pt|1np)", name):
        t[NAMES[k]] = int(n)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--copper-value", type=float, default=1.0, help="value of the copper coin in EGP (default 1)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    values = {"1 EGP": 1.0, "50 pt": 0.5, "copper": args.copper_value}

    files = sorted(args.path.glob("*.jp*g")) if args.path.is_dir() else [args.path]
    args.out.mkdir(parents=True, exist_ok=True)
    exact = coins_total = coins_ok = 0
    for f in files:
        view, coins = count(cv2.imread(str(f)))
        vis, tally, total = annotate(view, coins, values)
        cv2.imwrite(str(args.out / f.name), vis)
        line = f"{f.name:36} {len(coins):2} coins  " + "  ".join(f"{n} x {k}" for k, n in tally.items() if n)
        line += f"  = {total:.2f} EGP"
        if args.evaluate:
            t = truth_from_name(f.name)
            ok = t == tally
            exact += ok
            coins_total += sum(t.values())
            coins_ok += sum(min(t[k], tally[k]) for k in t)
            line += "   OK" if ok else f"   WRONG (truth {t})"
        print(line)
    if args.evaluate:
        print(f"\nPhotos exactly right: {exact}/{len(files)}   coins counted and classified correctly: {coins_ok}/{coins_total}")


if __name__ == "__main__":
    main()
