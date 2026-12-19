"""assets/shake.png: the high-frequency camera motion (shake) before and after, clip 1."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stabilize import apply, frame_motions, hood_line, smooth, transforms

src = "clip1.mp4"
hood = hood_line(src)
mot, _ = frame_motions(src, hood)
_, corr = transforms(mot)
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); w, h = int(cap.get(3)), int(cap.get(4))
vi = cv2.VideoWriter("/tmp/in.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
vo = cv2.VideoWriter("/tmp/out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    vi.write(apply(f, (0, 0, 0, 0))); vo.write(apply(f, corr[i - 1] if i else (0, 0, 0, 0))); i += 1
vi.release(); vo.release()
shake = []
for p in ("/tmp/in.mp4", "/tmp/out.mp4"):
    m, _ = frame_motions(p, hood)
    tr = np.cumsum(m, 0)
    shake.append(tr - smooth(tr, 20))
t = np.arange(len(shake[0])) / fps
fig, ax = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
for k, lab in enumerate(["horizontal shake (px)", "vertical shake (px)"]):
    ax[k].plot(t, shake[0][:, k], lw=0.8, color="#e57373", label="as filmed")
    ax[k].plot(t, shake[1][:, k], lw=0.8, color="#1565c0", label="stabilised")
    ax[k].set_ylabel(lab); ax[k].grid(alpha=.3)
ax[0].legend(loc="upper right", fontsize=9); ax[1].set_xlabel("seconds")
ax[0].set_title("Clip 1: camera shake (motion minus its smooth trend), measured the same way on both videos")
plt.tight_layout(); plt.savefig("assets/shake.png", dpi=100)
