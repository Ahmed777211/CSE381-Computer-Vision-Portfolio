"""Dashcam video stabiliser: Lucas-Kanade optical flow -> camera path -> smooth -> re-warp.

1. Track corner features from frame to frame with pyramidal Lucas-Kanade.
2. Fit a similarity transform (shift, rotation, scale) per frame pair with RANSAC,
   so moving cars and the camera's own hood don't count as camera motion.
3. Add those up into the camera's path, smooth the path, and warp every frame by
   the difference between the smooth path and the real one.
Driving forward and turning are slow, smooth motions and survive the smoothing;
road bumps and hand shake are fast and get removed.
"""
import cv2
import numpy as np


def hood_line(path, n=40):
    """Rows below the car's hood never show the scene; find them like the lane
    detector does (a horizontal edge that stays put across frames)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    acc = None
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        acc = gy if acc is None else acc + gy
    cap.release()
    h, w = acc.shape
    prof = acc[:, int(0.2 * w):int(0.8 * w)].mean(1)
    lo = int(0.65 * h)
    return lo + int(np.argmax(prof[lo:int(0.97 * h)])) - int(0.01 * h)


def frame_motions(path, hood_y):
    """Per frame pair: (dx, dy, d_angle, d_log_scale) of the camera, plus how many points supported it."""
    cap = cv2.VideoCapture(path)
    ok, prev = cap.read()
    pg = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    # Track only distant scenery (upper part of the frame, above the road). Near
    # objects stream past at different speeds as the car drives forward (parallax),
    # which a single transform would mistake for shake.
    mask = np.zeros_like(pg); mask[int(0.12 * pg.shape[0]):int(0.55 * pg.shape[0])] = 255
    motions, support = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        p0 = cv2.goodFeaturesToTrack(pg, 400, 0.01, 12, mask=mask)
        m = (0.0, 0.0, 0.0, 0.0); n = 0
        if p0 is not None and len(p0) >= 10:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(pg, g, p0, None, winSize=(21, 21), maxLevel=3)
            good = st.ravel() == 1
            if good.sum() >= 10:
                A, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None:
                    s = np.hypot(A[0, 0], A[1, 0])
                    # The fitted transform rotates about the image corner (0,0); the
                    # correction rotates about the centre. Measure the shift of the
                    # centre, or every small rotation leaks into the shift.
                    cx, cy = pg.shape[1] / 2, pg.shape[0] / 2
                    mx, my = A @ np.array([cx, cy, 1.0])
                    # scale is left out: distant scenery barely grows, and what does is the drive itself
                    m = (mx - cx, my - cy, np.arctan2(A[1, 0], A[0, 0]), 0.0)
                    n = int(inl.sum())
        motions.append(m); support.append(n)
        pg = g
    cap.release()
    return np.array(motions), np.array(support)


def smooth(path_, radius):
    k = np.ones(2 * radius + 1) / (2 * radius + 1)
    padded = np.pad(path_, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, j], k, mode="valid") for j in range(path_.shape[1])], 1)


def transforms(motions, radius=20):
    """Correction for every frame = smooth path - real path (as a similarity transform)."""
    traj = np.cumsum(motions, 0)
    corr = smooth(traj, radius) - traj
    return traj, corr


def apply(frame, c, crop=0.06):
    h, w = frame.shape[:2]
    dx, dy, da, ds = c
    s = np.exp(ds) * (1 + 2 * crop)          # zoom in slightly to hide the moving borders
    # getRotationMatrix2D turns the opposite way to an angle measured from a fitted
    # transform (atan2 of its matrix), hence the minus sign
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -np.degrees(da), s)
    M[:, 2] += (dx, dy)
    return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def itf(frames):
    """Inter-frame transformation fidelity: mean PSNR between consecutive frames.
    Steadier video -> consecutive frames more alike -> higher ITF."""
    ps = []
    for a, b in zip(frames[:-1], frames[1:]):
        mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
        ps.append(10 * np.log10(255 ** 2 / max(mse, 1e-6)))
    return float(np.mean(ps))


def jitter(motions, radius=20):
    """High-frequency camera motion: what's left after removing the smooth path (px, degrees)."""
    traj = np.cumsum(motions, 0)
    hf = traj - smooth(traj, radius)
    return float(np.sqrt((hf[:, 0] ** 2 + hf[:, 1] ** 2).mean())), float(np.degrees(np.abs(hf[:, 2])).mean())
