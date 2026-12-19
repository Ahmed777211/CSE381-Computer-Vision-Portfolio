"""Shake before vs after, measured identically: the same motion estimator on the
original video and on the stabilised one (both full size, both zoomed the same)."""
import json, sys
import cv2, numpy as np
from stabilize import apply, frame_motions, hood_line, jitter, transforms

src = sys.argv[1]
hood = hood_line(src)
mot, _ = frame_motions(src, hood)
_, corr = transforms(mot)
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS)
w, h = int(cap.get(3)), int(cap.get(4))
vi = cv2.VideoWriter("/tmp/in.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
vo = cv2.VideoWriter("/tmp/out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    vi.write(apply(f, (0, 0, 0, 0)))                       # same zoom, no correction
    vo.write(apply(f, corr[i - 1] if i else (0, 0, 0, 0)))
    i += 1
vi.release(); vo.release()
m_in, _ = frame_motions("/tmp/in.mp4", hood)
m_out, _ = frame_motions("/tmp/out.mp4", hood)
a, b = jitter(m_in), jitter(m_out)
print(json.dumps({"clip": src, "shake_px_before": round(a[0], 2), "shake_px_after": round(b[0], 2),
                  "shake_deg_before": round(a[1], 3), "shake_deg_after": round(b[1], 3),
                  "frame_step_px_before": round(float(np.hypot(*m_in[:, :2].T).mean()), 2),
                  "frame_step_px_after": round(float(np.hypot(*m_out[:, :2].T).mean()), 2)}))
