"""Cut handwritten letters out of a photographed notebook page, AHCD-style.

The page has light ruled lines and dark pen ink, so a fixed dark threshold keeps
the ink and drops the lines. Arabic letters are often several pieces (a body plus
dots, or a hamza), so pieces are merged by dilating before labelling.
"""
import cv2
import numpy as np

INK_THRESHOLD = 80   # ruled lines read ~145 on this page, ink < 60


def ink_mask(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = (g < INK_THRESHOLD).astype(np.uint8) * 255
    # the notebook's spiral binding on the right edge is not writing
    ink[:, int(0.93 * ink.shape[1]):] = 0
    # where the page is darker, bits of ruled line survive the threshold: anything
    # long and thin horizontally is a line, not a letter
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1)))
    ink = cv2.subtract(ink, cv2.dilate(lines, np.ones((3, 1), np.uint8)))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # drop specks (paper texture, pen blots) so they can't bridge two letters
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = np.zeros(n, np.uint8)
    area, w, h = stats[1:, cv2.CC_STAT_AREA], stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
    flat_sliver = (h <= 4) & (w >= 2.5 * h)          # leftover ruled line: flat; a dot is round
    keep[1:] = (area >= 4) & ~flat_sliver
    return (keep[lab] * 255).astype(np.uint8)


def find_letters(img, min_area=35):
    """Return letter boxes (x, y, w, h) in reading order: rows top to bottom, right to left."""
    ink = ink_mask(img)
    # merge a letter's body with its dots: dots sit up to ~20 px above/below
    grouped = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 41)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(grouped)
    boxes = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        real = ink[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        if cv2.countNonZero(real) < min_area or (real > 0).any(axis=1).sum() < 8:
            continue  # pen specks
        ys, xs = np.nonzero(real)
        boxes.append((x + xs.min(), y + ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    # group into text rows by vertical centre, then right-to-left inside a row
    boxes.sort(key=lambda b: b[1] + b[3] / 2)
    rows, cur = [], []
    for b in boxes:
        if cur and (b[1] + b[3] / 2) - (cur[-1][1] + cur[-1][3] / 2) > 35:
            rows.append(cur)
            cur = []
        cur.append(b)
    if cur:
        rows.append(cur)
    return [sorted(r, key=lambda b: -(b[0] + b[2] / 2)) for r in rows], ink


def to_ahcd(ink, box, size=32, inner=18, stroke=1):
    """Crop one letter and make it look like an AHCD sample: white on black, centred.

    inner and stroke were chosen to match AHCD statistics (letters ~17 px across,
    strokes ~1.9 px, ~7% ink), not by trying them against my labelled page.
    """
    x, y, w, h = box
    crop = ink[y:y + h, x:x + w]
    s = inner / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = small
    # match AHCD's stroke width (~3 px) after shrinking a thin pen line
    _, out = cv2.threshold(out, 40, 255, cv2.THRESH_BINARY)
    if stroke > 1:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (stroke, stroke)))
    return cv2.GaussianBlur(out, (3, 3), 0)
