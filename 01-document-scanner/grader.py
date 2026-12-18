# Copied from 05-bubble-sheet-grader: used only by evaluate.py to find the printed markers.
"""Bubble-sheet grader.

Pipeline: find the 4 black corner markers -> homography to the flat template
-> remove uneven lighting -> measure how much of each bubble is inked ->
decide the answer per question, flagging blanks, double marks and partial fills.
"""
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

# ---- template geometry (mm on an A4 page; matches the printed sheet) ------------
PX = 6.0                       # working resolution of the rectified sheet: 6 px per mm
PAGE_W, PAGE_H = 210, 297
MARKERS_MM = np.float32([[17, 17], [193, 17], [193, 280], [17, 280]])  # TL TR BR BL centres
BUBBLE_R_MM = 3.2
OPTIONS = "ABCD"
N_QUESTIONS = 20

FILLED = 0.75   # ink fraction of the inner disc: real fills read ~1.0, empty bubbles <= 0.20
PARTIAL = 0.35  # between PARTIAL and FILLED is a half-hearted mark -> manual review (ours read 0.54)


def bubble_centre_mm(q, opt):
    col, i = divmod(q - 1, 10)
    x0 = 30 if col == 0 else 115
    return x0 + 14 + OPTIONS.index(opt) * 9, 58 + i * 10.5


# ---- step 1: find the corner markers --------------------------------------------
def _marker_candidates(gray):
    h, w = gray.shape
    # dark, solid, square blobs. Otsu on a lightly blurred image separates ink from paper.
    # Shadows make a black marker and a shaded patch of paper look alike in raw
    # brightness. Dividing by a local background estimate (a closing that is wider
    # than a marker, so markers disappear from it) leaves contrast against the
    # surrounding paper, which a marker has and a shadow does not.
    k = max(31, (min(h, w) // 14) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    flat = cv2.divide(gray, cv2.GaussianBlur(bg, (0, 0), k / 4), scale=255)
    blur = cv2.GaussianBlur(flat, (5, 5), 0)
    _, bw = cv2.threshold(blur, 110, 255, cv2.THRESH_BINARY_INV)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    min_area, max_area = (0.00015 * h * w), (0.01 * h * w)
    for c in contours:
        area = cv2.contourArea(c)
        if not (min_area < area < max_area):
            continue
        # A square seen at an angle is a convex quadrilateral (often a skewed one),
        # while a filled bubble stays round: approximating the outline separates them.
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.06 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if area / hull_area < 0.9:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) == 0 or max(rw, rh) / min(rw, rh) > 2.5:
            continue
        # must be properly black inside, not a grey shadow or marble vein
        m = np.zeros_like(gray)
        cv2.drawContours(m, [c], -1, 255, -1)
        if cv2.mean(flat, mask=m)[0] > 90:
            continue
        cands.append((cx, cy, area))
    return cands


def _order(pts):
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


_TEMPLATE_SMALL = None


def _template_small():
    """The blank printed sheet at 1 px/mm, normalised, for verifying marker choices."""
    global _TEMPLATE_SMALL
    if _TEMPLATE_SMALL is None:
        import os
        t = cv2.imread(os.path.join(os.path.dirname(__file__), "template.png"), cv2.IMREAD_GRAYSCALE)
        t = cv2.resize(t, (PAGE_W, PAGE_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        _TEMPLATE_SMALL = (t - t.mean()) / (t.std() + 1e-6)
    return _TEMPLATE_SMALL


def _match_score(gray, quad):
    """Normalised correlation between the photo rectified by `quad` and the template."""
    H = cv2.getPerspectiveTransform(quad, MARKERS_MM)
    w = cv2.warpPerspective(gray, H, (PAGE_W, PAGE_H), flags=cv2.INTER_AREA,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    w = (w - w.mean()) / (w.std() + 1e-6)
    return float((w * _template_small()).mean())


def find_markers(gray):
    """Return the 4 marker centres (TL, TR, BR, BL), or None.

    Filled bubbles can look like dark blobs too, so every plausible set of 4
    candidates is checked the robust way: rectify the photo with it and measure
    how well the result matches the printed template. Only the real markers
    line the bubble grid, title and corners up with the template.
    """
    cands = _marker_candidates(gray)
    if len(cands) < 4:
        return None
    # compare on the shadow-corrected image, so a dark patch can't decide the match
    h, w = gray.shape
    k = max(31, (min(h, w) // 14) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    small = cv2.GaussianBlur(cv2.divide(gray, cv2.GaussianBlur(bg, (0, 0), k / 4), scale=255), (0, 0), 1.5)
    target = (MARKERS_MM[1, 0] - MARKERS_MM[0, 0]) / (MARKERS_MM[3, 1] - MARKERS_MM[0, 1])
    best, best_score = None, -np.inf
    for combo in combinations(cands, 4):
        q = _order([(c[0], c[1]) for c in combo])
        if len({tuple(p) for p in q.round().tolist()}) < 4:
            continue
        if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.int32)):
            continue
        top, bot = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
        lef, rig = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
        ratio = ((top + bot) / 2) / ((lef + rig) / 2 + 1e-6)
        if not (target / 2 < ratio < target * 2):
            continue
        if cv2.contourArea(q) < 0.04 * gray.size:
            continue
        score = _match_score(small, q)
        if score > best_score:
            best, best_score = q, score
    if best_score < 0.3:
        return None
    return best


# ---- step 2: rectify ---------------------------------------------------------------
def rectify(img, markers):
    dst = MARKERS_MM * PX
    H = cv2.getPerspectiveTransform(markers, dst)
    return cv2.warpPerspective(img, H, (int(PAGE_W * PX), int(PAGE_H * PX)), flags=cv2.INTER_CUBIC), H


def flatten_light(gray):
    """Divide out the slowly varying illumination (shadows, gradients)."""
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    bg = cv2.GaussianBlur(bg, (0, 0), 15)
    flat = cv2.divide(gray, bg, scale=255)
    return flat


# ---- step 3: read the bubbles -------------------------------------------------------
@dataclass
class SheetResult:
    answers: list                 # per question: 'A'..'D', 'BLANK', 'MULTI(AB)', 'PARTIAL(C)'
    fill: np.ndarray              # (20, 4) ink fraction per bubble
    score: int = 0
    flags: list = field(default_factory=list)
    rectified: np.ndarray = None
    markers: np.ndarray = None


def read_bubbles(flat):
    _, ink = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    r_in = int(BUBBLE_R_MM * PX * 0.62)   # inner disc only: ignore the printed outline
    disc = np.zeros((2 * r_in + 1, 2 * r_in + 1), np.uint8)
    cv2.circle(disc, (r_in, r_in), r_in, 1, -1)
    fill = np.zeros((N_QUESTIONS, 4))
    for q in range(1, N_QUESTIONS + 1):
        for k, o in enumerate(OPTIONS):
            x, y = (np.array(bubble_centre_mm(q, o)) * PX).round().astype(int)
            # allow a little misregistration: take the best of small shifts
            best = 0
            for dx in (-3, 0, 3):
                for dy in (-3, 0, 3):
                    patch = ink[y + dy - r_in:y + dy + r_in + 1, x + dx - r_in:x + dx + r_in + 1]
                    best = max(best, (patch[disc > 0] > 0).mean())
            fill[q - 1, k] = best
    return fill


def decide(fill):
    answers = []
    for row in fill:
        full = [OPTIONS[k] for k in range(4) if row[k] >= FILLED]
        half = [OPTIONS[k] for k in range(4) if PARTIAL <= row[k] < FILLED]
        if len(full) > 1:
            answers.append(f"MULTI({''.join(full)})")
        elif len(full) == 1 and not half:
            answers.append(full[0])
        elif len(full) == 1 and half:
            answers.append(f"MULTI({''.join(sorted(full + half))})")
        elif half:
            answers.append(f"PARTIAL({''.join(half)})")
        else:
            answers.append("BLANK")
    return answers


def grade(img, key):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    markers = find_markers(gray)
    if markers is None:
        raise RuntimeError("Could not find the 4 corner markers")
    rect, _ = rectify(img, markers)
    flat = flatten_light(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY))
    fill = read_bubbles(flat)
    answers = decide(fill)
    res = SheetResult(answers, fill, rectified=rect, markers=markers)
    res.score = sum(a == k for a, k in zip(answers, key))
    res.flags = [f"Q{i + 1}:{a.split('(')[0]}" for i, a in enumerate(answers) if len(a) > 1]
    return res


def annotate(res, key):
    """Draw the verdict for every question on the rectified sheet."""
    vis = res.rectified.copy()
    for q in range(1, N_QUESTIONS + 1):
        a, k = res.answers[q - 1], key[q - 1]
        kx, ky = (np.array(bubble_centre_mm(q, k)) * PX).astype(int)
        r = int(BUBBLE_R_MM * PX * 1.25)
        if a == k:
            cv2.circle(vis, (kx, ky), r, (40, 170, 40), 3)              # correct: green
        elif len(a) == 1:
            ax, ay = (np.array(bubble_centre_mm(q, a)) * PX).astype(int)
            cv2.circle(vis, (ax, ay), r, (40, 40, 220), 3)              # wrong: red
            cv2.circle(vis, (kx, ky), r, (40, 170, 40), 2)              # show the right one
        else:
            x0, y = (np.array(bubble_centre_mm(q, 'A')) * PX).astype(int)
            cv2.rectangle(vis, (x0 - r - 6, y - r - 4), (x0 + int(27 * PX) + r + 6, y + r + 4),
                          (0, 165, 255), 3)                              # review: orange box
    cv2.putText(vis, f"Score: {res.score}/{N_QUESTIONS}", (int(25 * PX), int(185 * PX)),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (40, 40, 40), 4, cv2.LINE_AA)
    if res.flags:
        cv2.putText(vis, "Review: " + ", ".join(res.flags), (int(25 * PX), int(197 * PX)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 120, 255), 3, cv2.LINE_AA)
    return vis
