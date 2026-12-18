"""Scan photographed documents into flat, clean pages and a PDF.

    python scan.py data/answer_key.jpeg                 # one photo -> results/answer_key_scan.png
    python scan.py data --mode bw --pdf scans.pdf       # a whole folder -> black-and-white PDF
    python scan.py data --a4                            # force A4 proportions (exact for A4 paper)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from scanner import A4, scan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--mode", choices=["color", "bw"], default="color")
    ap.add_argument("--a4", action="store_true", help="use A4 proportions instead of estimating them")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--pdf", type=Path, help="also collect all pages into one PDF")
    args = ap.parse_args()
    files = sorted(args.path.glob("*.jp*g")) + sorted(args.path.glob("*.png")) if args.path.is_dir() else [args.path]
    args.out.mkdir(parents=True, exist_ok=True)
    pages = []
    for f in files:
        try:
            page, quad, method, _ = scan(cv2.imread(str(f)), mode=args.mode, aspect=A4 if args.a4 else None)
        except RuntimeError as e:
            print(f"{f.name:24} skipped: {e}")
            continue
        out = args.out / f"{f.stem}_scan.png"
        cv2.imwrite(str(out), page)
        pages.append(page)
        print(f"{f.name:24} page found by {method:12} -> {out}")
    if args.pdf and pages:
        from PIL import Image
        ims = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in pages]
        ims[0].save(args.pdf, save_all=True, append_images=ims[1:], resolution=150)
        print(f"{len(pages)} pages -> {args.pdf}")


if __name__ == "__main__":
    main()
