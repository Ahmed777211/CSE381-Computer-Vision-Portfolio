"""Merge a bracket of phone photos into one HDR image.

    python run_hdr.py data/dark.jpeg data/normal.jpeg data/bright.jpeg --out results/
Writes fusion.jpg (Mertens exposure fusion), hdr.jpg (linear merge + tone map),
radiance.hdr (the radiance map) and metrics.json.
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
from hdr import (align, align_features, clipped, debevec, dynamic_range_stops, exposure_times, fusion,
                 local_detail, measured_exposures, merge_linear, misalignment, order_by_brightness, tonemap)

ap = argparse.ArgumentParser()
ap.add_argument("photos", nargs="+")
ap.add_argument("--out", type=Path, default=Path("results"))
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

ims, paths = order_by_brightness([cv2.imread(p) for p in args.photos], args.photos)
ref = len(ims) // 2
m = {"misalignment_px": {"none": misalignment(ims), "mtb_shift": misalignment(align(ims))}}
ims, _ = align_features(ims, ref)
m["misalignment_px"]["sift_homography"] = misalignment(ims)
rel = measured_exposures(ims, ref)
times, src = exposure_times(paths)
m["exposure_ev_measured"] = [round(float(np.log2(r)), 2) for r in rel]
m["exposure_ev_assumed"] = [round(float(np.log2(t / times[ref])), 2) for t in times]

fu = fusion(ims)
hdr = merge_linear(ims, rel)
tm = tonemap(hdr)
deb, _, _ = debevec(ims, times)
m["dynamic_range_stops"] = round(dynamic_range_stops(hdr), 1)
for name, img in [("input_" + Path(p).stem, i) for p, i in zip(paths, ims)] + \
                 [("fusion", fu), ("hdr_tonemapped", tm), ("debevec_assumed_ev", deb)]:
    hi, lo = clipped(img)
    m[name] = {"blown_%": round(100 * hi, 2), "crushed_%": round(100 * lo, 2), "local_contrast": round(local_detail(img), 1)}
cv2.imwrite(str(args.out / "fusion.jpg"), fu, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(str(args.out / "hdr.jpg"), tm, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(str(args.out / "debevec_assumed_ev.jpg"), deb, [cv2.IMWRITE_JPEG_QUALITY, 85])
cv2.imwrite(str(args.out / "radiance.hdr"), hdr.astype(np.float32))
json.dump(m, open(args.out / "metrics.json", "w"), indent=1)
print(json.dumps(m, indent=1))
