"""Lane detector you can audit line by line: colour + edges, Hough, and temporal smoothing.

Per clip, once:   calibrate()  finds the car's hood (pixels that never change) and the
                  vanishing point (where lane-like lines meet), which give the road ROI.
Per frame:        lane-paint mask -> edges -> Hough segments -> pick the two boundaries
                  of my lane -> fit a line to each -> smooth over time -> draw.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


# ---- calibration --------------------------------------------------------------------
@dataclass
class Calib:
    h: int
    w: int
    hood_y: int        # first row of the hood (everything below is ignored)
    horizon_y: int     # vanishing point height
    vp_x: int          # vanishing point column

    def roi_mask(self):
        top = self.horizon_y + int(0.06 * self.h)   # a little below the horizon: far away is unreliable
        bot = self.hood_y - 4
        poly = np.array([[0, bot], [self.w - 1, bot],
                         [min(self.w - 1, self.vp_x + 0.18 * self.w), top],
                         [max(0, self.vp_x - 0.18 * self.w), top]], np.int32)
        m = np.zeros((self.h, self.w), np.uint8)
        cv2.fillPoly(m, [poly], 255)
        return m, poly


def find_hood(frames):
    """The hood's top edge sits in the same place in every frame, while the road's
    edges move. Average a horizontal-edge map over many frames: the hood edge is the
    strongest row that survives the averaging."""
    acc = None
    for f in frames:
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        acc = gy if acc is None else acc + gy
    h, w = acc.shape
    prof = acc[:, int(0.2 * w):int(0.8 * w)].mean(1)
    lo = int(0.65 * h)   # the horizon is steady too; the hood is always in the bottom third
    y = lo + int(np.argmax(prof[lo:int(0.97 * h)]))
    return max(lo, y - int(0.01 * h))


def find_vanishing_point(frames, hood_y):
    """Intersect pairs of long, steep line segments; the median intersection is the
    vanishing point of the road."""
    pts = []
    for f in frames:
        h, w = f.shape[:2]
        e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0), 60, 150)
        e[hood_y:] = 0
        e[:int(0.35 * h)] = 0
        segs = cv2.HoughLinesP(e, 1, np.pi / 180, 40, minLineLength=int(0.06 * h), maxLineGap=20)
        if segs is None:
            continue
        lines = []
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            if x1 == x2:
                continue
            m = (y2 - y1) / (x2 - x1)
            if 0.3 < abs(m) < 3:
                lines.append((m, y1 - m * x1))
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                (m1, c1), (m2, c2) = lines[i], lines[j]
                if np.sign(m1) == np.sign(m2) or abs(m1 - m2) < 0.2:
                    continue
                x = (c2 - c1) / (m1 - m2)
                y = m1 * x + c1
                if 0 <= x < w and 0.25 * h < y < hood_y:
                    pts.append((x, y))
    if len(pts) < 5:
        return frames[0].shape[1] // 2, int(0.55 * frames[0].shape[0])
    pts = np.array(pts)
    return int(np.median(pts[:, 0])), int(np.median(pts[:, 1]))


def calibrate(path, n=60):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    h, w = frames[0].shape[:2]
    hood = find_hood(frames)
    vx, vy = find_vanishing_point(frames, hood)
    cal = Calib(h, w, hood, vy, vx)
    # Refine the vanishing point from lane paint only (buildings and poles fool the
    # first estimate): stack paint over the first ~8 s and intersect the long lines.
    roi = np.zeros((h, w), np.uint8)
    roi[int(0.3 * h):hood] = 255
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    mem, lines = [], []
    for k in range(min(total, 240)):
        ok, f = cap.read()
        if not ok:
            break
        segs, _ = segments(f, roi, mem)
        if k % 6:
            continue
        for x1, y1, x2, y2 in segs:
            if y1 != y2 and np.hypot(x2 - x1, y2 - y1) > 0.08 * h:
                a = (x2 - x1) / (y2 - y1)
                if abs(a) < 2.5:
                    lines.append((a, x1 - a * y1))
    cap.release()
    pts = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            (a1, b1), (a2, b2) = lines[i], lines[j]
            if abs(a1 - a2) < 0.15:
                continue
            y = (b2 - b1) / (a1 - a2)
            x = a1 * y + b1
            if 0.25 * h < y < hood and -0.5 * w < x < 1.5 * w:
                pts.append((x, y))
    if len(pts) > 20:
        pts = np.array(pts)
        cal.vp_x, cal.horizon_y = int(np.median(pts[:, 0])), int(np.median(pts[:, 1]))
    return cal


# ---- per frame ----------------------------------------------------------------------
def paint_mask(frame):
    """Lane paint is bright and unsaturated (white) or yellow. Asphalt is neither.
    The brightness threshold adapts to the frame, so dusk and glare both work."""
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    L, S = hls[..., 1], hls[..., 2]
    road = L[int(0.6 * L.shape[0]):int(0.75 * L.shape[0]), int(0.2 * L.shape[1]):int(0.8 * L.shape[1])]
    # relative to the asphalt, not absolute: under an overcast sky the paint can read
    # only ~140 while the asphalt is ~100
    med = float(np.median(road))
    mad = float(np.median(np.abs(road - med)))
    thr = med + max(22.0, 4 * mad)
    white = (L >= thr) & (S < 90)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 70, 110), (35, 255, 255)) > 0
    return ((white | yellow) * 255).astype(np.uint8)


def thin_paint(mask, w):
    """Keep only paint-shaped blobs: lane markings are narrow; a white car, a sign or
    a bright wall is not."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        fill = area / float(bw * bh)
        # wide AND solid = an object, not a painted line (a long diagonal line has low fill)
        if area < 15 or (bw > 0.12 * w and fill > 0.35) or area > 0.02 * mask.size:
            continue
        keep[i] = True
    return (keep[lab] * 255).astype(np.uint8)


def segments(frame, roi, memory=None):
    """Hough segments from the outline of the paint mask.

    Running Canny on the photo itself failed under an overcast sky: dashes only
    ~40 grey levels brighter than asphalt gave no edges at all inside the road
    area. The paint mask already separates paint from asphalt, so its outline is
    a clean edge map whatever the light.

    `memory` (a list) keeps the last few frames' masks: as the car drives forward,
    each dash slides down the image, so OR-ing ~10 frames turns a dashed line into
    a solid one that Hough finds easily.
    """
    paint = paint_mask(frame) & roi
    paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    paint = thin_paint(paint, frame.shape[1])
    if memory is not None:
        memory.append(paint)
        del memory[:-10]
        paint = np.bitwise_or.reduce(np.stack(memory), axis=0)
    e = cv2.morphologyEx(paint, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    segs = cv2.HoughLinesP(e, 1, np.pi / 180, 25, minLineLength=25, maxLineGap=30)
    return ([] if segs is None else segs.reshape(-1, 4)), e  # OpenCV 4 gives (N,1,4), OpenCV 5 (N,4)


@dataclass
class Line:
    """x = a*y + b (lines are steep, so x as a function of y is well behaved)."""
    a: float
    b: float

    def x(self, y):
        return self.a * y + self.b


def pick_boundaries(segs, cal):
    """Find the two boundaries of my lane.

    Every lane line points at the vanishing point. Lines are sorted by where they
    cross the bottom of the road area: the nearest crossing left of the car's centre
    is the left boundary, the nearest on the right is the right one. (Splitting by
    the sign of the slope, the textbook way, fails when the camera isn't pointing
    straight down the lane: then both boundaries can lean the same way.)
    """
    y_bot = cal.hood_y
    cx = cal.w / 2
    cands = []
    for x1, y1, x2, y2 in segs:
        if y1 == y2:
            continue
        a = (x2 - x1) / (y2 - y1)          # dx/dy
        if abs(a) > 2.5:                    # too flat: crossings, stop lines, shadows
            continue
        b = x1 - a * y1
        if abs(a * cal.horizon_y + b - cal.vp_x) > 0.12 * cal.w:
            continue                        # doesn't point at the vanishing point
        cands.append((a * y_bot + b, a, b, np.hypot(x2 - x1, y2 - y1), (x1, y1, x2, y2)))

    def fit(side):
        ok = [c for c in cands if (c[0] < cx if side == "L" else c[0] >= cx)]
        if not ok:
            return None
        ref = max(ok, key=lambda c: c[0]) if side == "L" else min(ok, key=lambda c: c[0])
        group = [c for c in ok if abs(c[0] - ref[0]) < 0.05 * cal.w]
        # anchor the fit at the vanishing point so short fragments can't tilt it
        ys, xs, ws = [cal.horizon_y], [cal.vp_x], [sum(c[3] for c in group)]
        for _, _, _, ln, (x1, y1, x2, y2) in group:
            ys += [y1, y2]; xs += [x1, x2]; ws += [ln, ln]
        a, b = np.polyfit(ys, xs, 1, w=np.sqrt(ws))
        return Line(a, b)

    return fit("L"), fit("R")


@dataclass
class Tracker:
    """Exponential smoothing plus sanity checks, so one bad frame can't make the lane jump."""
    cal: Calib
    alpha: float = 0.25
    max_jump: float = 0.07      # largest believable frame-to-frame move, as a fraction of width
    coast: int = 12             # frames to keep a boundary after losing it
    L: Line = None
    R: Line = None
    missL: int = 0
    missR: int = 0
    history: list = field(default_factory=list)

    def _update(self, old, new, miss):
        y = self.cal.hood_y
        if new is not None and old is not None and abs(new.x(y) - old.x(y)) > self.max_jump * self.cal.w:
            new = None                                    # implausible jump: treat as a miss
        if new is None:
            miss += 1
            return (old if miss <= self.coast else None), miss, False
        if old is None:
            return new, 0, True
        k = self.alpha
        return Line((1 - k) * old.a + k * new.a, (1 - k) * old.b + k * new.b), 0, True

    widths: list = field(default_factory=list)
    inferred: str = ""          # "L" or "R" when that boundary is inferred, not seen

    def _through_vp(self, x_bottom):
        """The line from the vanishing point to a given crossing at the bottom."""
        y0, y1 = self.cal.horizon_y, self.cal.hood_y
        a = (x_bottom - self.cal.vp_x) / (y1 - y0)
        return Line(a, self.cal.vp_x - a * y0)

    def step(self, l, r):
        y = self.cal.hood_y
        if l is not None and r is not None:
            width = r.x(y) - l.x(y)
            if not (0.25 * self.cal.w < width < 1.3 * self.cal.w):
                l = r = None                              # not a plausible lane
        self.L, self.missL, seenL = self._update(self.L, l, self.missL)
        self.R, self.missR, seenR = self._update(self.R, r, self.missR)
        self.inferred = ""
        if seenL and seenR:
            self.widths.append(self.R.x(y) - self.L.x(y))
            del self.widths[:-150]
            # let the vanishing point follow the road (curves, phone angle changes)
            a1, b1, a2, b2 = self.L.a, self.L.b, self.R.a, self.R.b
            if abs(a1 - a2) > 0.05:
                vy = (b2 - b1) / (a1 - a2)
                vx = a1 * vy + b1
                if 0.3 * self.cal.h < vy < self.cal.hood_y and abs(vx - self.cal.vp_x) < 0.15 * self.cal.w:
                    self.cal.vp_x = int(0.95 * self.cal.vp_x + 0.05 * vx)
                    self.cal.horizon_y = int(0.95 * self.cal.horizon_y + 0.05 * vy)
        if len(self.widths) >= 15:
            wdt = float(np.median(self.widths))
            if self.L is None and self.R is not None:
                self.L, self.inferred = self._through_vp(self.R.x(y) - wdt), "L"
            elif self.R is None and self.L is not None:
                self.R, self.inferred = self._through_vp(self.L.x(y) + wdt), "R"
        self.history.append((seenL, seenR,
                             None if self.L is None else self.L.x(y),
                             None if self.R is None else self.R.x(y), self.inferred))
        return self.L, self.R


def offset(cal, L, R):
    """How far the camera is from the lane centre, as a fraction of lane width (0 = centred)."""
    if L is None or R is None:
        return None
    y = cal.hood_y
    lx, rx = L.x(y), R.x(y)
    return (cal.w / 2 - (lx + rx) / 2) / (rx - lx)


def _dashed(img, p0, p1, col, th, n=12):
    for k in range(0, n, 2):
        a = p0 + (p1 - p0) * k / n
        b = p0 + (p1 - p0) * (k + 1) / n
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), col, th, cv2.LINE_AA)


def draw(frame, cal, L, R, inferred="", baseline=None):
    out = frame.copy()
    top = cal.horizon_y + int(0.08 * cal.h)
    bot = cal.hood_y
    if L is not None and R is not None:
        poly = np.array([[L.x(bot), bot], [L.x(top), top], [R.x(top), top], [R.x(bot), bot]], np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [poly], (60, 200, 60))
        out = cv2.addWeighted(layer, 0.3, out, 0.7, 0)
    for side, ln in (("L", L), ("R", R)):
        if ln is None:
            continue
        p0, p1 = np.array([ln.x(bot), bot], float), np.array([ln.x(top), top], float)
        if side == inferred:   # not seen this frame: drawn dashed, from the remembered lane width
            _dashed(out, p0, p1, (255, 200, 0), 4)
        else:
            cv2.line(out, tuple(p0.astype(int)), tuple(p1.astype(int)), (0, 200, 255), 6, cv2.LINE_AA)
    off = offset(cal, L, R)
    # A phone on the dashboard is rarely at the car's centre or pointing straight
    # ahead, so "offset from the image centre" is biased. Warn on drift away from
    # the car's own usual position in the lane (the clip's median offset) instead.
    if off is not None and baseline is not None:
        off = off - baseline
    if off is None:
        msg, col = "lane lost", (0, 0, 255)
    elif abs(off) > 0.2:
        msg, col = f"DRIFTING {'RIGHT' if off > 0 else 'LEFT'} ({abs(off):.0%})", (0, 0, 255)
    else:
        msg, col = f"in lane ({off:+.0%})", (40, 160, 40)
    cv2.rectangle(out, (0, 0), (cal.w, 46), (255, 255, 255), -1)
    cv2.putText(out, msg, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    return out


def process(path, out_path=None, every=1):
    cal = calibrate(path)
    roi, poly = cal.roi_mask()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    tr = Tracker(cal)
    memory = []
    writer = None
    if out_path:
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (cal.w, cal.h))
    i = 0
    frames_out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        segs, _ = segments(f, roi, memory)
        L, R = tr.step(*pick_boundaries(segs, cal))
        if i % every == 0:
            vis = draw(f, cal, L, R, tr.inferred)
            if writer:
                writer.write(vis)
            frames_out.append(i)
        i += 1
    cap.release()
    if writer:
        writer.release()
    return cal, tr
