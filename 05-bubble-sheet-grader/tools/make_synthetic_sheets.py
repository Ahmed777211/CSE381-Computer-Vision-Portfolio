"""Generate synthetic photographed bubble sheets with known ground truth.

Each sheet is the printed template, filled with pen-like marks, then warped
into a phone-photo perspective on a desk with uneven light, shadow and noise.
"""
import csv
import cv2
import numpy as np

rng = np.random.default_rng(381)
KEY = list("BCCADCABBD" "CAAACBDDAB")
OPTS = "ABCD"
DPI = 150
PX = DPI / 25.4  # pixels per mm


def bubble_center(q, opt):
    """Pixel centre of bubble (q = 1..20, opt = 'A'..'D') on the 150-dpi template."""
    col, i = divmod(q - 1, 10)
    x0 = 30 if col == 0 else 115
    x = (x0 + 14 + OPTS.index(opt) * 9) * PX
    y = (58 + i * 10.5) * PX
    return int(round(x)), int(round(y))


def pen_fill(img, c, colour, coverage=1.0):
    """Fill a bubble with irregular pen strokes. coverage < 1 leaves part of it empty."""
    r = 3.2 * PX * 0.92
    mask = np.zeros(img.shape[:2], np.uint8)
    n = 26
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = r * (1 + rng.normal(0, 0.05, n))
    pts = np.stack([c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang)], 1).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
    if coverage < 1.0:  # keep only a lower band: a half-hearted fill
        cut = int(c[1] + r - 2 * r * coverage)
        mask[:cut] = 0
    # stroke texture: slight brightness variation inside the mark
    tex = rng.normal(0, 18, img.shape[:2]).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.2)
    m = mask.astype(np.float32)[..., None] / 255
    ink = np.clip(np.array(colour, np.float32)[None, None, :] + tex[..., None], 0, 255)
    img[:] = (img * (1 - m) + ink * m).astype(np.uint8)


def handwrite(img, text, org, colour):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.35, colour, 2, cv2.LINE_AA)


def desk_background(h, w):
    base = np.array(rng.choice([(150, 165, 180), (95, 120, 150), (175, 178, 182), (70, 90, 115)]), np.float32)
    lo = rng.normal(0, 1, (h // 32 + 2, w // 32 + 2)).astype(np.float32)
    lo = cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC) * 18
    grain = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), 1.0)
    bg = base[None, None, :] + (lo + grain)[..., None]
    return np.clip(bg, 0, 255).astype(np.uint8)


def photograph(sheet, tilt, shadow):
    """Warp the flat sheet into a phone photo of it lying on a desk."""
    H, W = 2016, 1512
    sh, sw = sheet.shape[:2]
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    cx, cy, s = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-60, 60), rng.uniform(0.78, 0.9)
    hw, hh = sw * s / 2 * (W / sw) * 0.82, sh * s / 2 * (W / sw) * 0.82
    rot = np.deg2rad(rng.uniform(-12, 12))
    corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    corners = corners @ R.T
    # perspective: the far (top) edge gets shorter, like a phone held at an angle
    corners[:2, 0] *= 1 - tilt
    corners[:2, 1] *= 1 - tilt * 0.6
    dst = (corners + [cx, cy] + rng.normal(0, 8, (4, 2))).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    photo = desk_background(H, W)
    warped = cv2.warpPerspective(sheet, M, (W, H), flags=cv2.INTER_LINEAR)
    pmask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (W, H))
    pmask = cv2.GaussianBlur(pmask, (3, 3), 0)
    a = pmask.astype(np.float32)[..., None] / 255
    photo = (photo * (1 - a) + warped * a).astype(np.uint8)

    # light: a broad gradient plus optional soft shadow (hand/phone)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = 1 - rng.uniform(0.05, 0.22) * ((xx / W) * rng.uniform(-1, 1) + (yy / H) * rng.uniform(0.2, 1))
    light = g
    if shadow:
        sm = np.zeros((H, W), np.uint8)
        x0, y0 = rng.uniform(0.15, 0.6) * W, rng.uniform(0.45, 0.75) * H
        poly = np.array([[x0, y0], [x0 + rng.uniform(300, 700), y0 - rng.uniform(0, 200)],
                         [W, H], [x0 - 200, H]], np.int32)
        cv2.fillPoly(sm, [poly], 255)
        sm = cv2.GaussianBlur(sm, (0, 0), 45).astype(np.float32) / 255
        light = light * (1 - 0.35 * sm)
    photo = np.clip(photo.astype(np.float32) * light[..., None], 0, 255)
    photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.6, 1.1))
    photo = np.clip(photo + rng.normal(0, 3.5, photo.shape), 0, 255).astype(np.uint8)
    return photo


# ---- the 11 students -----------------------------------------------------------
def wrong(q):
    return rng.choice([o for o in OPTS if o != KEY[q - 1]])


SHEETS = [
    # name, number of deliberate wrong answers, special problems {q: kind}
    ("Student 01", 0, {}),
    ("Student 02", 2, {}),
    ("Student 03", 3, {}),
    ("Student 04", 5, {}),
    ("Student 05", 6, {}),
    ("Student 06", 8, {}),
    ("Student 07", 10, {}),
    ("Student 08", 13, {}),
    ("Student 09", 4, {7: "MULTI", 14: "BLANK"}),
    ("Student 10", 3, {3: "PARTIAL", 18: "MULTI"}),
    ("Student 11", 2, {5: "BLANK", 11: "BLANK", 16: "PARTIAL"}),
]

template = cv2.imread("template.png")
rows = []
for idx, (name, n_wrong, problems) in enumerate(SHEETS, 1):
    sheet = template.copy()
    pen = [(120, 35, 30), (40, 30, 30), (130, 50, 20)][idx % 3]  # BGR: blue, black, navy
    handwrite(sheet, name, (int(43 * PX), int(33 * PX)), pen)
    handwrite(sheet, f"23{rng.integers(1000, 9999)}", (int(128 * PX), int(33 * PX)), pen)

    free = [q for q in range(1, 21) if q not in problems]
    wrong_qs = set(rng.choice(free, n_wrong, replace=False).tolist()) if n_wrong else set()
    truth = []
    for q in range(1, 21):
        kind = problems.get(q)
        if kind == "BLANK":
            truth.append("BLANK")
        elif kind == "MULTI":
            a, b = KEY[q - 1], wrong(q)
            pen_fill(sheet, bubble_center(q, a), pen)
            pen_fill(sheet, bubble_center(q, b), pen)
            truth.append(f"MULTI({''.join(sorted(a + b))})")
        elif kind == "PARTIAL":
            pen_fill(sheet, bubble_center(q, KEY[q - 1]), pen, coverage=0.35)
            truth.append(f"PARTIAL({KEY[q - 1]})")
        else:
            ans = wrong(q) if q in wrong_qs else KEY[q - 1]
            pen_fill(sheet, bubble_center(q, ans), pen)
            truth.append(ans)

    score = sum(t == k for t, k in zip(truth, KEY))
    photo = photograph(sheet, tilt=rng.uniform(0.04, 0.2), shadow=idx in (3, 6, 9, 10))
    fname = f"sheet_{idx:02d}.jpeg"
    cv2.imwrite(f"data/synthetic/{fname}", photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    flags = [f"Q{q}:{t.split('(')[0]}" for q, t in enumerate(truth, 1) if t[0] in "BMP" and len(t) > 1]
    rows.append([fname, name, score, ";".join(flags) or "none"] + truth)
    print(fname, name, f"{score}/20", flags)

with open("data/synthetic/ground_truth.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "student", "score_out_of_20", "flags"] + [f"Q{q}" for q in range(1, 21)])
    w.writerow(["answer_key.jpeg", "Answer Key", 20, "none"] + KEY)
    w.writerows(rows)
