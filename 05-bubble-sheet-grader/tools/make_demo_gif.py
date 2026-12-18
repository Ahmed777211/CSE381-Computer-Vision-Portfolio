"""Build assets/demo.gif: photo -> markers -> rectified -> graded, for one sheet."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from the project folder
import cv2
import imageio.v2 as imageio
import numpy as np
from grader import grade, annotate, flatten_light

KEY = list("BCCADCABBDCAAACBDDAB")
src = sys.argv[1] if len(sys.argv) > 1 else "data/real/sheet_10.jpeg"
img = cv2.imread(src)
res = grade(img, KEY)
H = 640  # frame height


def fit(im, label):
    im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    s = H / im.shape[0]
    im = cv2.resize(im, (int(im.shape[1] * s), H), interpolation=cv2.INTER_AREA)
    canvas = np.full((H + 50, 520, 3), 255, np.uint8)
    x = (520 - im.shape[1]) // 2
    canvas[50:, max(0, x):max(0, x) + min(520, im.shape[1])] = im[:, :520]
    cv2.putText(canvas, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


marked = img.copy()
for p in res.markers:
    cv2.circle(marked, tuple(int(v) for v in p), 28, (0, 200, 255), 6)
cv2.polylines(marked, [res.markers.astype(np.int32)], True, (0, 200, 255), 3)
flat = flatten_light(cv2.cvtColor(res.rectified, cv2.COLOR_BGR2GRAY))
frames = [
    fit(img, "1. Phone photo"),
    fit(marked, "2. Find the 4 corner markers"),
    fit(res.rectified, "3. Homography: flatten the page"),
    fit(flat, "4. Remove shadows"),
    fit(annotate(res, KEY), f"5. Graded: {res.score}/20, 2 flagged"),
]
imageio.mimsave("assets/demo.gif", frames, duration=[1.4, 1.4, 1.4, 1.4, 3.0], loop=0)
print("assets/demo.gif", [f.shape for f in frames][:1])
