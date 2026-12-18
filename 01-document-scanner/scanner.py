"""Document & ID scanner: angled phone photo of a page -> flat, clean scan.

1. find the page: edges -> largest convex quadrilateral (fallback: Hough lines,
   intersected to get corners, for pages whose outline is broken)
2. flatten: homography from the 4 corners to an upright rectangle
3. clean up: divide out uneven lighting, then either keep colour or make a crisp
   black-and-white scan with adaptive thresholding
"""
import cv2
import numpy as np

A4 = 297 / 210


def order_corners(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def _edges(gray):
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    v = np.median(g)
    e = cv2.Canny(g, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    return cv2.dilate(e, np.ones((3, 3), np.uint8), iterations=2)


def _paper_region(img):
    """Pixels whose colour is close to the paper's, sampled from the middle of the photo.

    "Bright and grey" isn't enough: light tables and marble are bright and grey too.
    Paper is also very uniform, so distance in Lab colour space to the paper's own
    colour separates it much better. The threshold adapts to how uneven the light is.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    centre = lab[h // 3:2 * h // 3, w // 3:2 * w // 3].reshape(-1, 3)
    # the brightest half of the centre is paper (the rest may be ink)
    centre = centre[centre[:, 0] >= np.median(centre[:, 0])]
    ref = np.median(centre, 0)
    # paper vs a light table differs mostly in lightness, so lightness counts fully.
    # Shadows on the page fall out of the mask, but the convex hull later fills them back in.
    d = np.sqrt((lab[..., 0] - ref[0]) ** 2 + 2 * (lab[..., 1] - ref[1]) ** 2 + 2 * (lab[..., 2] - ref[2]) ** 2)
    d8 = np.clip(d * 4, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # keep only the blob that contains the centre
    n, lab_cc = cv2.connectedComponents(m)
    c = lab_cc[h // 2, w // 2]
    m = ((lab_cc == c) * 255).astype(np.uint8) if c else m
    return _grabcut_refine(img, m)


def _grabcut_refine(img, seed):
    """Shadowed paper and a light table can be equally bright; what differs is that
    the table has texture and mixed colours. GrabCut learns both colour models from
    the seed (sure paper = the seed's core, sure background = the photo's border)
    and recovers the shadowed parts of the page."""
    h, w = seed.shape
    s = 400 / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sd = cv2.resize(seed, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = np.full(sd.shape, cv2.GC_PR_BGD, np.uint8)
    mask[sd > 0] = cv2.GC_PR_FGD
    mask[cv2.erode(sd, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_FGD
    b = 4
    border = np.zeros_like(sd, bool)
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    mask[border & (sd == 0)] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return seed
    fg = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, cc = cv2.connectedComponents(fg)
    c = cc[cc.shape[0] // 2, cc.shape[1] // 2]
    if c:
        fg = ((cc == c) * 255).astype(np.uint8)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)


def _quad_from_mask(mask, min_frac):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_frac * mask.size:
            break
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                return order_corners(approx)
    return None


def _quad_from_lines(gray, min_frac):
    """Fallback: strongest lines from Hough, grouped into two directions, outermost pairs intersected."""
    e = _edges(gray)
    lines = cv2.HoughLines(e, 1, np.pi / 180, int(0.25 * min(gray.shape)))
    if lines is None or len(lines) < 4:
        return None
    lines = lines[:, 0]
    th = lines[:, 1]
    a = lines[np.abs(np.sin(th)) < 0.7]    # near-vertical
    b = lines[np.abs(np.sin(th)) >= 0.7]   # near-horizontal
    if len(a) < 2 or len(b) < 2:
        return None

    def extremes(ls, axis_cos):
        pos = ls[:, 0] / np.where(np.abs(axis_cos) < 1e-6, 1e-6, axis_cos)
        return ls[np.argmin(pos)], ls[np.argmax(pos)]
    v1, v2 = extremes(a, np.cos(a[:, 1]))
    h1, h2 = extremes(b, np.sin(b[:, 1]))

    def inter(l1, l2):
        (r1, t1), (r2, t2) = l1, l2
        A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
        return np.linalg.solve(A, [r1, r2])
    try:
        pts = [inter(v, h) for v in (v1, v2) for h in (h1, h2)]
    except np.linalg.LinAlgError:
        return None
    q = order_corners(pts)
    return q if cv2.contourArea(q) > min_frac * gray.size else None


def find_page(img, min_frac=0.15):
    """Return the page's 4 corners (TL, TR, BR, BL) in image pixels and how they were found."""
    h, w = img.shape[:2]
    s = 900 / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    s = min(s, 1.0)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    for method, q in (("paper region", lambda: _quad_from_mask(_paper_region(small), min_frac)),
                      ("edge contour", lambda: _quad_from_mask(_edges(gray), min_frac)),
                      ("Hough lines", lambda: _quad_from_lines(gray, min_frac))):
        quad = q()
        if quad is not None:
            return quad / s, method
    return None, "not found"


def refine_corners(img, quad, win=15):
    """Snap each corner to the strongest nearby corner response for sub-pixel accuracy."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = quad.reshape(-1, 1, 2).astype(np.float32).copy()
    cv2.cornerSubPix(gray, pts, (win, win), (-1, -1),
                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    # only accept small moves: a page corner with a busy background can pull it off
    moved = np.linalg.norm(pts.reshape(4, 2) - quad, axis=1)
    return np.where(moved[:, None] < win, pts.reshape(4, 2), quad).astype(np.float32)


def flatten(img, quad, width=None, aspect=None):
    """Warp the page to an upright rectangle.

    If aspect is None it's estimated from the corner distances (fine for small tilts).
    Pass aspect=A4 for paper you know is A4, which is exact at any tilt.
    """
    tl, tr, br, bl = quad
    wpx = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    hpx = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if aspect is None:
        aspect = hpx / wpx
    W = int(width or wpx)
    H = int(round(W * aspect))
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC), M


def clean(page, mode="color"):
    """'color': even out lighting. 'bw': crisp black-and-white like a photocopy."""
    k = max(31, (min(page.shape[:2]) // 20) | 1)
    out = []
    for ch in cv2.split(page):
        bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out.append(cv2.divide(ch, cv2.GaussianBlur(bg, (0, 0), k / 6), scale=255))
    even = cv2.merge(out)
    if mode == "bw":
        g = cv2.cvtColor(even, cv2.COLOR_BGR2GRAY)
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    return even


def scan(img, mode="color", aspect=None, width=1240):
    quad, method = find_page(img)
    if quad is None:
        raise RuntimeError("no page found")
    quad = refine_corners(img, quad)
    page, M = flatten(img, quad, width=width, aspect=aspect)
    return clean(page, mode), quad, method, M
