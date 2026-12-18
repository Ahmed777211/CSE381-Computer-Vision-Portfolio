"""Egyptian coin counter.

Pipeline: find the reference card -> homography to a metric top-down view ->
find coins with the Hough circle transform -> measure each coin's real diameter
and colour -> classify (1 EGP / 50 piastres / copper coin) -> total value.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# Reference card lying flat next to the coins. Measured with a ruler.
CARD_MM = (90.0, 54.0)  # long side, short side
PX_PER_MM = 8           # resolution of the rectified, metric view

# Coin catalogue: real diameter (mm) and value in EGP.
COINS = {
    "1 EGP": {"diameter": 25.0, "value": 1.00},
    "50 pt": {"diameter": 23.0, "value": 0.50},
    "copper": {"diameter": 23.0, "value": 1.00},  # the copper-coloured 1 EGP coin
}


@dataclass
class Coin:
    x: float
    y: float
    r_px: float
    diameter_mm: float
    ring_sat: float     # colour saturation of the outer ring
    centre_sat: float   # ... and of the centre
    hue: float          # mean hue (OpenCV 0-180 scale)
    label: str = "?"


# ---- 1. reference card ---------------------------------------------------------
def find_card(img):
    """The card is the largest dark, solid quadrilateral. Returns 4 corners TL,TR,BR,BL."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 80, 255, cv2.THRESH_BINARY_INV)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(approx) == 4 and cv2.contourArea(c) > 0.03 * g.size:
            best = approx.reshape(4, 2).astype(np.float32)
            break
    if best is None:
        raise RuntimeError("reference card not found")
    s, d = best.sum(1), np.diff(best, axis=1).ravel()
    tl, br = best[np.argmin(s)], best[np.argmax(s)]
    tr, bl = best[np.argmin(d)], best[np.argmax(d)]
    return np.float32([tl, tr, br, bl])


def metric_view(img, card):
    """Warp the whole photo so the table plane is seen from straight above at PX_PER_MM.

    The card's corners are mapped to a perfect CARD_MM rectangle, which fixes both
    the scale and any camera tilt. The card can lie either way round.
    """
    top = np.linalg.norm(card[1] - card[0])
    side = np.linalg.norm(card[3] - card[0])
    w_mm, h_mm = CARD_MM if top >= side else CARD_MM[::-1]
    # place the card where it already is (roughly), so the coins stay in frame
    h, w = img.shape[:2]
    scale_now = top / w_mm                     # current px per mm, approx
    k = PX_PER_MM / scale_now
    x0, y0 = card[0] * k
    dst = np.float32([[x0, y0], [x0 + w_mm * PX_PER_MM, y0],
                      [x0 + w_mm * PX_PER_MM, y0 + h_mm * PX_PER_MM], [x0, y0 + h_mm * PX_PER_MM]])
    H = cv2.getPerspectiveTransform(card, dst)
    out_size = (int(w * k), int(h * k))
    warped = cv2.warpPerspective(img, H, out_size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    card_mask = np.zeros(warped.shape[:2], np.uint8)
    cv2.fillConvexPoly(card_mask, dst.astype(np.int32), 255)
    card_mask = cv2.dilate(card_mask, np.ones((25, 25), np.uint8))
    return warped, card_mask, H


# ---- 2. coins ---------------------------------------------------------------------
def find_coins(view, card_mask):
    g = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    g = cv2.medianBlur(g, 5)
    r_min = int(9.0 * PX_PER_MM)    # smallest coin ~18 mm across
    r_max = int(14.5 * PX_PER_MM)   # largest ~29 mm
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=int(1.6 * r_min),
                               param1=120, param2=38, minRadius=r_min, maxRadius=r_max)
    coins = []
    if circles is None:
        return coins
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    for x, y, r in circles[0]:
        if card_mask[int(min(y, g.shape[0] - 1)), int(min(x, g.shape[1] - 1))]:
            continue  # the logo on the card has round shapes too
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        ring = (d2 > (0.78 * r) ** 2) & (d2 < (0.92 * r) ** 2)
        centre = d2 < (0.5 * r) ** 2
        whole = d2 < (0.9 * r) ** 2
        coins.append(Coin(float(x), float(y), float(r), 2 * r / PX_PER_MM,
                          float(hsv[..., 1][ring].mean()), float(hsv[..., 1][centre].mean()),
                          float(np.median(hsv[..., 0][whole]))))
    return coins


# ---- 3. classify -------------------------------------------------------------------
RING_SAT_SILVER = 110  # 1 EGP has a silver (low-saturation) outer ring
HUE_COPPER = 18.5      # copper is redder than brass (lower hue)


def classify(coin):
    """Colour rules, from measurements on my photos (see README):
    the 1 EGP ring reads 59-84 saturation, brass/copper coins 134+;
    copper hue 15-16, brass 21-24."""
    if coin.ring_sat < RING_SAT_SILVER:
        return "1 EGP"
    if coin.hue < HUE_COPPER:
        return "copper"
    return "50 pt"


def count(img):
    card = find_card(img)
    view, card_mask, H = metric_view(img, card)
    coins = find_coins(view, card_mask)
    for c in coins:
        c.label = classify(c)
    return view, coins


COLOURS = {"1 EGP": (60, 180, 60), "50 pt": (0, 170, 255), "copper": (40, 60, 200)}


def annotate(view, coins, values):
    vis = view.copy()
    for c in coins:
        col = COLOURS[c.label]
        cv2.circle(vis, (int(c.x), int(c.y)), int(c.r_px), col, 5, cv2.LINE_AA)
        txt = c.label
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(vis, (int(c.x - tw / 2 - 4), int(c.y - th / 2 - 6)),
                      (int(c.x + tw / 2 + 4), int(c.y + th / 2 + 6)), (255, 255, 255), -1)
        cv2.putText(vis, txt, (int(c.x - tw / 2), int(c.y + th / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    tally = {k: sum(c.label == k for c in coins) for k in COLOURS}
    total = sum(values[k] * n for k, n in tally.items())
    lines = [f"{len(coins)} coins   total {total:.2f} EGP"] + \
            [f"{n} x {k}" for k, n in tally.items() if n]
    box_h = 30 + 45 * len(lines)
    overlay = vis.copy()
    cv2.rectangle(overlay, (10, 10), (520, box_h), (255, 255, 255), -1)
    vis = cv2.addWeighted(overlay, 0.85, vis, 0.15, 0)
    for i, line in enumerate(lines):
        cv2.putText(vis, line, (25, 55 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.3 if i == 0 else 1.0,
                    (20, 20, 20), 3, cv2.LINE_AA)
    return vis, tally, total
