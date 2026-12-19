"""Sanity check with known answers: shake a still frame by a random walk of shifts
and small rotations, then check the stabiliser removes it.

    python test_synthetic.py some_video.mp4
"""
import sys
import cv2, numpy as np
from stabilize import apply, frame_motions, transforms

cap = cv2.VideoCapture(sys.argv[1]); cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
ok, base = cap.read(); h, w = base.shape[:2]
rng = np.random.default_rng(0); n = 120
true = np.cumsum(rng.normal(0, 3, (n, 2)), 0); ang = np.cumsum(rng.normal(0, 0.002, n))
vw = cv2.VideoWriter("/tmp/syn.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
for (tx, ty), a in zip(true, ang):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(a), 1.0); M[:, 2] += (tx, ty)
    vw.write(cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REFLECT))
vw.release()
mot, _ = frame_motions("/tmp/syn.mp4", int(0.95 * h))
err = np.abs(mot[:, :2] - np.diff(true, axis=0)).mean()
_, corr = transforms(mot, radius=10 ** 6)          # target: perfectly still
cap = cv2.VideoCapture("/tmp/syn.mp4")
vw = cv2.VideoWriter("/tmp/syn_out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
for i in range(n):
    ok, f = cap.read(); vw.write(apply(f, corr[i - 1] if i else (0, 0, 0, 0), crop=0))
vw.release()
mo, _ = frame_motions("/tmp/syn_out.mp4", int(0.95 * h))
b, a = np.hypot(*mot[:, :2].T).mean(), np.hypot(*mo[:, :2].T).mean()
print(f"motion estimate error {err:.2f} px/frame; shake {b:.2f} -> {a:.2f} px/frame ({1 - a / b:.0%} removed)")
