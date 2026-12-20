"""Stitch photos taken left to right from one spot into a panorama.

    python stitch.py data/scene1_*.jpeg --out results/scene1.jpg
    python stitch.py data/scene1_*.jpeg --planar       # flat projection, for comparison
"""
import argparse, json, glob
import cv2
from panorama import stitch

ap = argparse.ArgumentParser()
ap.add_argument("photos", nargs="+")
ap.add_argument("--out", default="panorama.jpg")
ap.add_argument("--planar", action="store_true", help="flat projection instead of cylindrical")
ap.add_argument("--fov", type=float, default=60, help="horizontal field of view of one photo, degrees")
a = ap.parse_args()
paths = sorted(sum((glob.glob(p) for p in a.photos), []))
ims = [cv2.imread(p) for p in paths]
import numpy as np
f = None if a.planar else ims[0].shape[1] / (2 * np.tan(np.radians(a.fov) / 2))
import sys
pano, rep = stitch(ims, cylinder_f=f, log=lambda *m: print(*m, file=sys.stderr))
cv2.imwrite(a.out, pano, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(json.dumps(rep, indent=1))
