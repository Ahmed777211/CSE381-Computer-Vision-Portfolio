"""assets/features.png (why the colour rules separate the coins) and assets/demo.gif."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from coins import (HUE_COPPER, RING_SAT_SILVER, annotate, count, find_card, find_coins, metric_view)

# --- feature scatter over every coin in the data set
pts = {"1 EGP": [], "50 pt": [], "copper": []}
for f in sorted(Path("data").glob("*.jpeg")):
    _, coins = count(cv2.imread(str(f)))
    for c in coins:
        pts[c.label].append((c.ring_sat, c.hue, c.diameter_mm))
colours = {"1 EGP": "#3a9d3a", "50 pt": "#e8a100", "copper": "#c0392b"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, v in pts.items():
    v = np.array(v)
    ax[0].scatter(v[:, 0], v[:, 1], s=28, c=colours[k], label=f"{k} ({len(v)})", alpha=.85, edgecolors="white", linewidths=.5)
    ax[1].hist(v[:, 2], bins=np.arange(20, 30, .5), color=colours[k], alpha=.6, label=k)
ax[0].axvline(RING_SAT_SILVER, ls="--", c="k", lw=1); ax[0].axhline(HUE_COPPER, ls=":", c="k", lw=1)
ax[0].set_xlabel("saturation of the outer ring"); ax[0].set_ylabel("hue (OpenCV 0-180)")
ax[0].set_title("Colour separates all three coins"); ax[0].legend(loc="center right", framealpha=.95)
ax[1].set_xlabel("measured diameter (mm)"); ax[1].set_ylabel("coins")
ax[1].set_title("Size alone overlaps: 25 mm vs 23 mm"); ax[1].legend()
plt.tight_layout(); plt.savefig("assets/features.png", dpi=110)

# --- demo gif on one photo
src = cv2.imread("data/10x1egp_2x1np_3x50pt_touch.jpeg")
card = find_card(src)
view, mask, _ = metric_view(src, card)
coins = find_coins(view, mask)
VAL = {"1 EGP": 1.0, "50 pt": 0.5, "copper": 0.0}
s1 = src.copy(); cv2.polylines(s1, [card.astype(np.int32)], True, (0, 200, 255), 6)
s2 = view.copy()
for c in coins:
    cv2.circle(s2, (int(c.x), int(c.y)), int(c.r_px), (255, 120, 0), 5, cv2.LINE_AA)
from coins import classify
for c in coins:
    c.label = classify(c)
s3, _, _ = annotate(view, coins, VAL)


def fit(im, label, H=640, W=500):
    s = H / im.shape[0]
    im = cv2.resize(im, (int(im.shape[1] * s), H), interpolation=cv2.INTER_AREA)[:, :W]
    out = np.full((H + 50, W, 3), 255, np.uint8)
    x = (W - im.shape[1]) // 2
    out[50:, x:x + im.shape[1]] = im
    cv2.putText(out, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, .8, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


frames = [fit(src, "1. Phone photo"), fit(s1, "2. Card = known size (90x54 mm)"),
          fit(view, "3. Top-down view at 8 px/mm"), fit(s2, "4. Hough circles"),
          fit(s3, "5. Classified by colour + total")]
imageio.mimsave("assets/demo.gif", frames, duration=[1.3, 1.3, 1.3, 1.3, 3.0], loop=0)
print("done")
