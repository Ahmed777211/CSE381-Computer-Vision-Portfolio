"""Panorama stitcher: SIFT -> ratio test -> RANSAC homography -> exposure match -> feathered blend.

My Lab 7 version 'stitched' a panorama from a homography fitted to 4 of 32 matches,
which collapsed one photo into a single point. This version checks every
homography before trusting it and drops photos that don't connect.
"""
from dataclasses import dataclass

import cv2
import numpy as np

SIFT = cv2.SIFT_create(nfeatures=4000)


@dataclass
class PairResult:
    H: np.ndarray        # maps image b into image a
    matches: int         # after the ratio test
    inliers: int         # after RANSAC
    rmse: float          # reprojection error of the inliers, px
    ok: bool
    reason: str = ""


def features(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return SIFT.detectAndCompute(g, None)


def homography_is_sane(H, shape):
    """Reject homographies that can't come from turning a camera: a degenerate fit
    squashes an image to a sliver or a point, flips it, or stretches it hugely."""
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(c, H).reshape(4, 2)
    if not cv2.isContourConvex(p.astype(np.float32).reshape(-1, 1, 2)):
        return False, "warped image is not convex"
    area = cv2.contourArea(p) / (w * h)
    if not 0.4 < area < 2.5:
        return False, f"warped area x{area:.2f}"
    det = np.linalg.det(H[:2, :2] / H[2, 2])
    if det <= 0:
        return False, "flips the image"
    return True, ""


def match_pair(fa, fb, shape_b, ratio=0.75):
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None:
        return PairResult(None, 0, 0, np.inf, False, "no features")
    raw = cv2.BFMatcher().knnMatch(db, da, k=2)
    good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 12:
        return PairResult(None, len(good), 0, np.inf, False, f"only {len(good)} matches")
    src = np.float32([kb[m.queryIdx].pt for m in good])
    dst = np.float32([ka[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0, maxIters=5000, confidence=0.999)
    if H is None:
        return PairResult(None, len(good), 0, np.inf, False, "RANSAC failed")
    inl = mask.ravel().astype(bool)
    proj = cv2.perspectiveTransform(src[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    rmse = float(np.sqrt(np.mean(np.sum((proj - dst[inl]) ** 2, 1))))
    n_in = int(inl.sum())
    # enough support: absolute count and a reasonable share of the matches
    if n_in < 25 or n_in < 0.2 * len(good):
        return PairResult(H, len(good), n_in, rmse, False, f"only {n_in} inliers of {len(good)}")
    sane, why = homography_is_sane(H, shape_b)
    return PairResult(H, len(good), n_in, rmse, sane, why)


def cylindrical(img, f):
    """Project onto a cylinder: for a camera turning in place, neighbouring photos
    then differ by (almost) a pure shift, which keeps wide panoramas from stretching."""
    h, w = img.shape[:2]
    ys, xs = np.indices((h, w), np.float32)
    theta = (xs - w / 2) / f
    hh = (ys - h / 2) / f
    X, Y, Z = np.sin(theta), hh, np.cos(theta)
    mapx = (f * X / Z + w / 2).astype(np.float32)
    mapy = (f * Y / Z + h / 2).astype(np.float32)
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def stitch(images, cylinder_f=None, log=print):
    """Stitch photos taken left to right. Returns (panorama, report)."""
    if cylinder_f:
        images = [cylindrical(im, cylinder_f) for im in images]
    feats = [features(im) for im in images]
    pairs = []
    for i in range(len(images) - 1):
        r = match_pair(feats[i], feats[i + 1], images[i + 1].shape)
        pairs.append(r)
        log(f"  photo {i + 1} <- {i + 2}: {r.matches} matches, {r.inliers} inliers, "
            f"reprojection {r.rmse:.2f} px  {'OK' if r.ok else 'REJECTED: ' + r.reason}")
    # keep the longest run of photos connected by good pairs
    runs, cur = [], [0]
    for i, r in enumerate(pairs):
        if r.ok:
            cur.append(i + 1)
        else:
            runs.append(cur)
            cur = [i + 1]
    runs.append(cur)
    keep = max(runs, key=len)
    if len(keep) < 2:
        raise RuntimeError("no two neighbouring photos overlap enough to stitch")
    dropped = [i + 1 for i in range(len(images)) if i not in keep]
    if dropped:
        log(f"  dropped photo(s) {dropped}: they don't connect to the rest")

    # chain homographies into the frame of the middle photo (spreads distortion evenly)
    ref = keep[len(keep) // 2]
    T = {ref: np.eye(3)}
    for i in range(ref - 1, keep[0] - 1, -1):           # photos left of ref: H(i<-i+1) inverse
        T[i] = T[i + 1] @ np.linalg.inv(pairs[i].H)
    for i in range(ref + 1, keep[-1] + 1):              # right of ref
        T[i] = T[i - 1] @ pairs[i - 1].H

    # canvas
    corners = []
    for i in keep:
        h, w = images[i].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(c, T[i]).reshape(4, 2))
    allc = np.vstack(corners)
    x0, y0 = np.floor(allc.min(0)).astype(int)
    x1, y1 = np.ceil(allc.max(0)).astype(int)
    if (x1 - x0) * (y1 - y0) > 60e6:
        raise RuntimeError("panorama would be enormous: a homography is still wrong")
    off = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    W, Hc = x1 - x0, y1 - y0

    warped, weights = [], []
    for i in keep:
        im = images[i]
        valid = np.full(im.shape[:2], 255, np.uint8)
        if cylinder_f:
            valid = (im.max(2) > 0).astype(np.uint8) * 255
        M = off @ T[i]
        wi = cv2.warpPerspective(im, M, (W, Hc), flags=cv2.INTER_LINEAR)
        vm = cv2.warpPerspective(valid, M, (W, Hc), flags=cv2.INTER_NEAREST)
        # feather: weight grows with distance from the photo's own edge
        dist = cv2.distanceTransform((vm > 0).astype(np.uint8), cv2.DIST_L2, 5)
        warped.append(wi.astype(np.float32))
        weights.append(dist)

    # exposure compensation: match each photo's brightness to the reference in the overlap
    gains = [1.0] * len(keep)
    ri = keep.index(ref)
    for k in list(range(ri - 1, -1, -1)) + list(range(ri + 1, len(keep))):
        nb = k + 1 if k < ri else k - 1
        ov = (weights[k] > 0) & (weights[nb] > 0)
        if ov.sum() > 1000:
            a = warped[k][ov].mean()
            b = warped[nb][ov].mean() * gains[nb]
            gains[k] = float(np.clip(b / max(a, 1e-3), 0.7, 1.4))
    acc = np.zeros((Hc, W, 3), np.float32)
    wsum = np.zeros((Hc, W), np.float32)
    for im, wt, g in zip(warped, weights, gains):
        acc += im * g * wt[..., None]
        wsum += wt
    pano = np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)
    pano[wsum == 0] = 0

    # seam quality: brightness difference between neighbours where they overlap
    seam = []
    for k in range(len(keep) - 1):
        ov = (weights[k] > 0) & (weights[k + 1] > 0)
        if ov.sum():
            d = np.abs(warped[k][ov] * gains[k] - warped[k + 1][ov] * gains[k + 1]).mean()
            seam.append(float(d))
    report = {"used": [i + 1 for i in keep], "dropped": dropped,
              "pairs": [{"pair": f"{i + 1}-{i + 2}", "matches": p.matches, "inliers": p.inliers,
                         "rmse_px": round(p.rmse, 2), "ok": p.ok, "reason": p.reason}
                        for i, p in enumerate(pairs)],
              "gains": [round(g, 3) for g in gains], "overlap_abs_diff": [round(s, 1) for s in seam],
              "size": [int(W), int(Hc)]}
    return crop_valid(pano, wsum > 0), report


def crop_valid(pano, valid, tol=0.003):
    """Trim the black border: shave whichever edge still has the most empty pixels,
    a little at a time, until every edge is (almost) fully covered."""
    ys, xs = np.nonzero(valid)
    t, b, l, r = ys.min(), ys.max(), xs.min(), xs.max()
    while b - t > 20 and r - l > 20:
        miss = {"t": 1 - valid[t, l:r + 1].mean(), "b": 1 - valid[b, l:r + 1].mean(),
                "l": 1 - valid[t:b + 1, l].mean(), "r": 1 - valid[t:b + 1, r].mean()}
        side = max(miss, key=miss.get)
        if miss[side] <= tol:
            break
        step = max(1, int(0.005 * ((b - t) if side in "tb" else (r - l))))
        if side == "t": t += step
        elif side == "b": b -= step
        elif side == "l": l += step
        else: r -= step
    return pano[t:b + 1, l:r + 1]
