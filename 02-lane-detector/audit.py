import sys, cv2, numpy as np
from run import track
from lanes import calibrate
path, tag = sys.argv[1], sys.argv[2]
cal = calibrate(path); _, offs, _ = track(path, cal); base = float(np.nanmedian(offs))
cal = calibrate(path)
n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
keep = set(np.linspace(20, n - 10, 20).astype(int))
_, _, kept = track(path, cal, baseline=base, keep=keep)
tiles = []
for k, i in enumerate(sorted(kept)):
    v = kept[i][int(0.35 * cal.h):cal.hood_y + 10]
    v = cv2.resize(v, (300, int(300 * v.shape[0] / v.shape[1])))
    cv2.putText(v, f"#{k + 1}", (8, v.shape[0] - 10), 0, 0.8, (0, 0, 255), 2)
    tiles.append(v)
cv2.imwrite(f"audit_{tag}.jpg", np.vstack([np.hstack(tiles[r * 5:r * 5 + 5]) for r in range(4)]))
