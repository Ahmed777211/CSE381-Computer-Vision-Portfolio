import cv2, numpy as np
import imageio.v2 as imageio
from hdr import align, align_features, fusion

def lab(im, text, W=330):
    im = cv2.resize(im, (W, int(W * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
    bar = np.full((40, W, 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([bar, im])

def row(items):
    h = max(i.shape[0] for i in items)
    return np.hstack([np.vstack([i, np.full((h - i.shape[0], i.shape[1], 3), 255, np.uint8)]) for i in items])

P = ["data/dark.jpeg", "data/normal.jpeg", "data/bright.jpeg"]
raw = [cv2.imread(p) for p in P]
ims, _ = align_features(raw)
fu, tm, deb = cv2.imread("results/fusion.jpg"), cv2.imread("results/hdr.jpg"), cv2.imread("results/debevec_assumed_ev.jpg")
cv2.imwrite("assets/inputs.jpg", row([lab(ims[0], "dark (-2.8 EV)"), lab(ims[1], "normal"), lab(ims[2], "'bright' (+0.2 EV)")]), [cv2.IMWRITE_JPEG_QUALITY, 85])
cv2.imwrite("assets/results.jpg", row([lab(ims[1], "best single photo"), lab(fu, "exposure fusion"), lab(tm, "HDR merge + tone map")]), [cv2.IMWRITE_JPEG_QUALITY, 85])
cv2.imwrite("assets/debevec_fail.jpg", row([lab(deb, "Debevec, assumed -2/0/+2 EV"), lab(tm, "my merge, measured EV")]), [cv2.IMWRITE_JPEG_QUALITY, 85])

# ghosting zoom: tree edge against sky
mtb = fusion(align(raw)); sift = fu
h, w = sift.shape[:2]
def crop(im, cy=0.37, cx=0.62, s=0.17):
    H, W = im.shape[:2]; y, x, d = int(cy * H), int(cx * W), int(s * W)
    return cv2.resize(im[y:y + d, x:x + d], (330, 330), interpolation=cv2.INTER_NEAREST)
cv2.imwrite("assets/ghosting.jpg", row([lab(crop(mtb), "aligned by shift (MTB)"), lab(crop(sift), "aligned by SIFT homography")]), [cv2.IMWRITE_JPEG_QUALITY, 90])

# gif: normal -> HDR toggle
fr = [cv2.cvtColor(lab(ims[1], "single photo", 420), cv2.COLOR_BGR2RGB), cv2.cvtColor(lab(tm, "HDR (3 photos merged)", 420), cv2.COLOR_BGR2RGB)]
imageio.mimsave("assets/demo.gif", fr, duration=[1.5, 1.5], loop=0)
print("ok")
