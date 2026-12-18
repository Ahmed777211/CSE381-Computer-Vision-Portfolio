"""How flat is the scan? Measured with the printed corner markers on my answer sheets.

Each sheet has four black squares printed at the corners of a 176 x 263 mm
rectangle. The scanner only uses the page outline, not the markers. After it
flattens the page, the markers should form a perfect rectangle of that shape.

My printer shrank the sheet to ~91% ("fit to page"), so the markers' absolute
position on the paper isn't known exactly. The test therefore fits the best
scale + shift (+ tiny rotation) of the ideal rectangle to the found markers, and
reports what's left over: any remaining error is distortion the scanner failed to
remove (wrong corners, wrong perspective), not printer scaling.
"""
import glob
import sys

import cv2
import numpy as np

from grader import find_markers
from scanner import A4, find_page, flatten, refine_corners

PX = 6  # px per mm in the flattened page
IDEAL = np.array([[17, 17], [193, 17], [193, 280], [17, 280]], float)


def residual_mm(found):
    """Best similarity fit IDEAL -> found; return per-marker leftover distance in mm."""
    M, _ = cv2.estimateAffinePartial2D(IDEAL.astype(np.float32), found.astype(np.float32))
    fitted = IDEAL @ M[:, :2].T + M[:, 2]
    scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
    return np.linalg.norm(fitted - found, axis=1), scale


def main(folder):
    errs, rows, scales = [], [], []
    for f in sorted(glob.glob(f"{folder}/*.jp*g")):
        img = cv2.imread(f)
        quad, method = find_page(img)
        if quad is None:
            rows.append((f, "page not found")); continue
        quad = refine_corners(img, quad)
        page, _ = flatten(img, quad, width=210 * PX, aspect=A4)
        mk = find_markers(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY))
        if mk is None:
            rows.append((f, "markers not found")); continue
        e, scale = residual_mm(mk / PX)
        errs.append(e)
        scales.append(scale)
        rows.append((f.split("/")[-1], method, e.mean(), e.max()))
    for r in rows:
        print(f"{r[0]:18} {r[1]:13} " + (f"mean {r[2]:.1f} mm  max {r[3]:.1f} mm" if len(r) > 2 else ""))
    e = np.concatenate(errs)
    print(f"\n{len(errs)}/{len(rows)} pages found.  Leftover distortion over {len(e)} markers: "
          f"mean {np.nanmean(e):.1f} mm, median {np.nanmedian(e):.1f} mm, max {np.nanmax(e):.1f} mm "
          f"(page is 210 x 297 mm)")
    print(f"Print scale found from the markers: {np.mean(scales):.1%} of the PDF (the printer's 'fit to page')")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
