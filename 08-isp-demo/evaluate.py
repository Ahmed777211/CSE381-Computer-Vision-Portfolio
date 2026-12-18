"""Measure each ISP stage against ground truth.

A simulated RAW has a known answer: the clean linear image and the exact colour
cast that was applied. That makes it possible to score demosaicing (PSNR) and
white balance (angular error of the estimated illuminant) instead of judging by eye.
"""
import json
import sys

import cv2
import numpy as np

from isp import (DEMOSAIC, gains_gray_world, gains_white_patch, normalise, psnr, simulate_raw,
                 srgb_to_linear)


def test_chart(size=768):
    """A sharp chart: Siemens star, fine text, colour patches. Hard on demosaicing."""
    img = np.full((size, size, 3), 235, np.uint8)
    c, R = (size // 3, size // 3), size // 3 - 20
    for k in range(36):
        a0, a1 = np.deg2rad(k * 10), np.deg2rad(k * 10 + 5)
        pts = np.array([c, (c[0] + R * np.cos(a0), c[1] + R * np.sin(a0)),
                        (c[0] + R * np.cos(a1), c[1] + R * np.sin(a1))], np.int32)
        cv2.fillPoly(img, [pts], (20, 20, 20), cv2.LINE_AA)
    cols = [(200, 40, 40), (40, 160, 60), (40, 70, 190), (230, 200, 40), (200, 60, 170), (60, 190, 200)]
    for i, col in enumerate(cols):
        x0 = 2 * size // 3 + 10 + (i % 2) * 110
        y0 = 40 + (i // 2) * 110
        cv2.rectangle(img, (x0, y0), (x0 + 95, y0 + 95), col, -1)
    for i, s in enumerate([0.5, 0.7, 0.9, 1.2]):
        cv2.putText(img, "CSE381 ISP demosaic test 0123456789", (20, 2 * size // 3 + 40 + i * 50),
                    cv2.FONT_HERSHEY_SIMPLEX, s, (25, 25, 25), 1, cv2.LINE_AA)
    for i in range(0, size, 4):  # fine vertical lines near Nyquist
        cv2.line(img, (i, size - 70), (i, size - 20), (30, 30, 30), 1)
    return img


def angular_error(est_gains, true_cast):
    """Angle between the estimated and true illuminant colour, in degrees (lower is better)."""
    est = 1 / np.asarray(est_gains, np.float64)
    tru = np.asarray(true_cast, np.float64)
    cos = est @ tru / (np.linalg.norm(est) * np.linalg.norm(tru))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def evaluate(name, rgb8):
    raw = simulate_raw(rgb8, noise=0.0)
    m = normalise(raw)
    h, w = m.shape
    truth = np.clip(srgb_to_linear(rgb8[:h, :w].astype(np.float32) / 255) * np.array(raw.meta["true_cast"]), 0, 1)
    res = {"image": name}
    for k, f in DEMOSAIC.items():
        res[f"psnr_{k}"] = round(psnr(f(m), truth), 2)
    # OpenCV's Bayer names refer to the 2nd row's pattern: an RGGB sensor is "BayerBG"
    ocv = cv2.cvtColor((m * 65535).astype(np.uint16), cv2.COLOR_BayerBG2RGB).astype(np.float32) / 65535
    res["psnr_opencv"] = round(psnr(ocv, truth), 2)
    rgb = DEMOSAIC["malvar"](m)
    res["wb_err_gray_world"] = round(angular_error(gains_gray_world(rgb), raw.meta["true_cast"]), 2)
    res["wb_err_white_patch"] = round(angular_error(gains_white_patch(rgb), raw.meta["true_cast"]), 2)
    return res


if __name__ == "__main__":
    out = [evaluate("test chart", test_chart())]
    for p in sys.argv[1:]:
        out.append(evaluate(p.split("/")[-1], cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)))
    for r in out:
        print(r)
    json.dump(out, open("results/metrics.json", "w"), indent=1)
