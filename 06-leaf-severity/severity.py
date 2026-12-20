"""Leaf disease severity: what share of a leaf is damaged?

1. Leaf vs background: leaves are saturated, the backdrop isn't (Otsu on HSV
   saturation), then keep the biggest blob and fill its holes, since grey mould or
   dead spots inside the leaf lose their saturation but still belong to the leaf.
2. Healthy vs damaged tissue, inside the leaf: healthy tissue is green. Anything
   whose hue falls outside the green band (yellowing, brown, black, grey) or that is
   very dark or washed out counts as damaged.
3. Severity = damaged pixels / leaf pixels.
"""
import cv2
import numpy as np

DAMAGE_HUE = 31          # OpenCV hue 0-180: below this is yellow, brown or red, i.e. not healthy green
MIN_CHROMA = 9           # pixels greyer than this carry no reliable hue (deep shade, glare)


def leaf_mask(bgr):
    # Colour strength (chroma) in Lab: a leaf, green or brown, is colourful; the
    # backdrop and the shadows cast on it are grey. Saturation in HSV fails here
    # because dark shadows get high HSV saturation from tiny colour differences.
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    c8 = np.clip(chroma * 4, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(c8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # a leaf is never blue or purple: those hues are a coloured backdrop
    hue = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)[..., 0]
    m[(hue > 100) & (hue < 170)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return m
    big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    m = (lab == big).astype(np.uint8) * 255
    # fill holes: flood the background from the border, everything not reached is leaf
    ff = m.copy()
    pad = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    for seed in [(0, 0), (m.shape[1] - 1, 0), (0, m.shape[0] - 1), (m.shape[1] - 1, m.shape[0] - 1)]:
        if ff[seed[1], seed[0]] == 0:
            cv2.floodFill(ff, pad, seed, 128)
    return np.where(ff == 128, 0, 255).astype(np.uint8)


def damage_mask(bgr, leaf):
    """Damaged = hue has left the green band (yellowing, brown or black spots).
    Darkness alone is NOT damage: shade darkens green but keeps its hue."""
    b = cv2.GaussianBlur(bgr, (3, 3), 0)
    h = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[..., 0]
    lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    off_green = ((h < DAMAGE_HUE) | (h > 100)) & (chroma >= MIN_CHROMA)
    # dead (necrotic) tissue is black: dark AND colourless. Shade on a healthy
    # leaf is dark too, but it stays green, so it keeps its chroma.
    v = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[..., 2]
    necrotic = (v < 70) & (chroma < MIN_CHROMA)
    dmg = (leaf > 0) & (off_green | necrotic)
    dmg = cv2.morphologyEx(dmg.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # the leaf's own outline is often a thin off-colour rim (blur, background bleed): ignore it
    inner = cv2.erode(leaf, np.ones((5, 5), np.uint8))
    return dmg & inner


def severity(bgr):
    leaf = leaf_mask(bgr)
    dmg = damage_mask(bgr, leaf)
    area = max(1, int((leaf > 0).sum()))
    return float((dmg > 0).sum()) / area, leaf, dmg


def overlay(bgr, leaf, dmg):
    out = bgr.copy()
    out[leaf == 0] = (out[leaf == 0] * 0.35).astype(np.uint8)
    red = np.zeros_like(out); red[..., 2] = 255
    m = dmg > 0
    out[m] = (0.45 * out[m] + 0.55 * red[m]).astype(np.uint8)
    cnts, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), 1)
    return out
