"""assets/demo.gif and assets/before_after.jpg."""
import cv2
import imageio.v2 as imageio
import numpy as np
from scanner import A4, _paper_region, clean, find_page, flatten, refine_corners

src = cv2.imread("data/answer_key.jpeg")   # the hardest one: big shadow across the page


def fit(im, label, H=620, W=470):
    im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    s = min(H / im.shape[0], W / im.shape[1])
    im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((H + 50, W, 3), 255, np.uint8)
    x, y = (W - im.shape[1]) // 2, 50 + (H - im.shape[0]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    cv2.putText(out, label, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


h, w = src.shape[:2]
s = 900 / max(h, w)
mask = cv2.resize(_paper_region(cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)), (w, h))
quad = refine_corners(src, find_page(src)[0])
q = src.copy()
cv2.polylines(q, [quad.astype(np.int32)], True, (0, 0, 255), 6)
for p in quad:
    cv2.circle(q, tuple(int(v) for v in p), 16, (0, 200, 255), -1)
flat, _ = flatten(src, quad, width=1240, aspect=A4)
colour, bw = clean(flat, "color"), clean(flat, "bw")
frames = [fit(src, "1. Phone photo"), fit(mask, "2. Paper vs table (Lab + GrabCut)"),
          fit(q, "3. Four corners"), fit(flat, "4. Flattened (homography)"),
          fit(colour, "5. Shadow removed"), fit(bw, "6. Black & white scan")]
imageio.mimsave("assets/demo.gif", frames, duration=[1.3, 1.3, 1.3, 1.3, 1.6, 2.5], loop=0)
ba = np.hstack([cv2.cvtColor(fit(src, "Before"), cv2.COLOR_RGB2BGR), cv2.cvtColor(fit(colour, "After"), cv2.COLOR_RGB2BGR)])
cv2.imwrite("assets/before_after.jpg", ba, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("ok")
