"""HDR from exposure brackets: align -> merge -> tone map, two ways.

1. Exposure fusion (Mertens 2007): blend the best-exposed parts of each photo
   directly. Needs no exposure times and no camera model.
2. True HDR (Debevec & Malik 1997): recover the camera's response curve, merge
   to a radiance map in real light units, then tone map it for the screen.
"""
import cv2
import numpy as np
from PIL import Image

EXPOSURE_TAG = 33434     # EXIF ExposureTime
EV_TAG = 37380           # EXIF ExposureBiasValue


def exposure_info(path):
    """Exposure time (s) and EV bias from EXIF, if the phone kept them."""
    try:
        exif = Image.open(path).getexif().get_ifd(0x8769)
        t = exif.get(EXPOSURE_TAG)
        ev = exif.get(EV_TAG)
        return (float(t) if t else None), (float(ev) if ev is not None else None)
    except Exception:
        return None, None


def exposure_times(paths, assumed_ev=(-2, 0, 2)):
    """Use EXIF times when present; otherwise fall back to the planned EV steps.
    Phones often keep the shutter time fixed and change ISO instead, so an EV
    bias is converted to an 'effective' time, which is what the merge needs."""
    info = [exposure_info(p) for p in paths]
    ts = [t for t, _ in info]
    evs = [e for _, e in info]
    if all(t for t in ts) and len(set(round(t, 6) for t in ts)) == len(ts):
        return np.float32(ts), "EXIF exposure times"
    if all(e is not None for e in evs) and len(set(evs)) == len(evs):
        return np.float32([2.0 ** e for e in evs]) / 60, "EXIF exposure bias (EV)"
    evs = sorted(assumed_ev)[:len(paths)]
    return np.float32([2.0 ** e for e in evs]) / 60, f"assumed EV {evs}"


def order_by_brightness(images, paths):
    m = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean() for im in images]
    o = np.argsort(m)
    return [images[i] for i in o], [paths[i] for i in o]


def align(images):
    """Hand-held brackets move a little: median threshold bitmaps (Ward 2003) are
    insensitive to exposure, so they can align a dark and a bright frame."""
    out = [im.copy() for im in images]
    cv2.createAlignMTB(max_bits=6).process(images, out)
    return out


def fusion(images):
    m = cv2.createMergeMertens().process(images)
    return np.clip(m * 255, 0, 255).astype(np.uint8)


def debevec(images, times):
    crf = cv2.createCalibrateDebevec(samples=120).process(images, times)
    hdr = cv2.createMergeDebevec().process(images, times, crf)
    ldr = cv2.createTonemapReinhard(gamma=2.2, intensity=0.0, light_adapt=0.8, color_adapt=0.0).process(hdr)
    ldr = np.nan_to_num(ldr)
    # stretch to the display range by percentiles (Reinhard output is often flat)
    lo, hi = np.percentile(ldr, 0.5), np.percentile(ldr, 99.5)
    out = np.clip((ldr - lo) / max(hi - lo, 1e-6), 0, 1)
    return (out * 255).astype(np.uint8), hdr, crf


def clipped(img):
    """Share of pixels with no usable detail: blown highlights or crushed shadows."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float((g >= 250).mean()), float((g <= 5).mean())


def local_detail(img):
    """Mean local contrast (std of grey level in 9x9 windows), a simple 'how much
    texture can you see' number."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    var = cv2.blur(g * g, (9, 9)) - mu * mu
    return float(np.sqrt(np.maximum(var, 0)).mean())


def dynamic_range_stops(hdr):
    lum = cv2.cvtColor(hdr.astype(np.float32), cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(lum[lum > 0], [1, 99])
    return float(np.log2(hi / lo))


def align_features(images, ref=1):
    """Align with a full homography (shift + rotation + scale), not just a shift.

    A dark and a bright frame look very different, so features are found on
    contrast-equalised (CLAHE) copies, where both show the same structure.
    Returns aligned images cropped to the area every frame covers, and the
    homographies used.
    """
    clahe = cv2.createCLAHE(3.0, (8, 8))
    sift = cv2.SIFT_create(4000)
    gray = [clahe.apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)) for im in images]
    kd = [sift.detectAndCompute(g, None) for g in gray]
    h, w = images[ref].shape[:2]
    out, valid, Hs = [], np.full((h, w), 255, np.uint8), []
    for i, im in enumerate(images):
        if i == ref:
            out.append(im.copy()); Hs.append(np.eye(3)); continue
        m = cv2.BFMatcher().knnMatch(kd[i][1], kd[ref][1], k=2)
        good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
        src = np.float32([kd[i][0][g.queryIdx].pt for g in good])
        dst = np.float32([kd[ref][0][g.trainIdx].pt for g in good])
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        Hs.append(H)
        out.append(cv2.warpPerspective(im, H, (w, h), flags=cv2.INTER_LINEAR))
        valid &= cv2.warpPerspective(np.full(im.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(cv2.erode(valid, np.ones((9, 9), np.uint8)))
    # largest box inside the common area (approximate: shrink the bounding box until full)
    t, b, l, r = ys.min(), ys.max(), xs.min(), xs.max()
    while (valid[t:b + 1, l:r + 1] == 0).any() and b - t > 50 and r - l > 50:
        t, b, l, r = t + 2, b - 2, l + 2, r - 2
    return [o[t:b + 1, l:r + 1] for o in out], Hs


def misalignment(images):
    """Mean distance between edges of each frame and the middle frame (lower = sharper merge)."""
    edges = [cv2.Canny(cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)), 60, 150)
             for i in images]
    ref = edges[1]
    dt = cv2.distanceTransform((ref == 0).astype(np.uint8), cv2.DIST_L2, 3)
    d = [float(dt[e > 0].mean()) for k, e in enumerate(edges) if k != 1]
    return float(np.mean(d))


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def measured_exposures(images, ref=1):
    """Each frame's real exposure relative to the reference, measured from pixels
    that are well exposed in both (phones don't apply exactly the EV you ask for)."""
    lin = [srgb_to_linear(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255) for im in images]
    g = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    ratios = []
    for i in range(len(images)):
        ok = (g[i] > 25) & (g[i] < 230) & (g[ref] > 25) & (g[ref] < 230)
        ratios.append(float(np.median(lin[i][ok] / np.maximum(lin[ref][ok], 1e-6))))
    return np.float32(ratios)


def merge_linear(images, rel):
    """Radiance map: undo the sRGB curve, divide by exposure, average with weights
    that trust mid-tones and ignore near-black and near-white pixels."""
    num = np.zeros(images[0].shape, np.float32)
    den = np.zeros(images[0].shape, np.float32)
    for im, t in zip(images, rel):
        z = im.astype(np.float32)
        w = 1 - np.abs(z - 127.5) / 127.5        # hat weight
        w = np.maximum(w, 1e-3) ** 2
        num += w * srgb_to_linear(z / 255) / t
        den += w
    return num / den


def tonemap(hdr, key=0.18, white=None):
    """Reinhard global operator on luminance, colours kept as ratios."""
    lum = 0.2126 * hdr[..., 2] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 0]
    lavg = np.exp(np.mean(np.log(lum + 1e-6)))
    L = key / lavg * lum
    Lw = white if white else np.percentile(L, 99.7)
    Ld = L * (1 + L / Lw ** 2) / (1 + L)
    out = hdr * (Ld / np.maximum(lum, 1e-6))[..., None]
    out = np.clip(out, 0, 1) ** (1 / 2.2)
    return (out * 255).astype(np.uint8)
