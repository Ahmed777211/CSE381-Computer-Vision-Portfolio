"""A small camera image signal processor (ISP): from raw Bayer data to a viewable photo.

Stages, in the order a camera runs them:
    1. black level + normalise   raw counts -> [0, 1] linear light
    2. demosaic                  one colour per pixel -> full RGB
    3. white balance             make neutral things neutral
    4. colour correction         camera RGB -> display RGB (optional matrix)
    5. gamma / tone curve        linear light -> sRGB for the screen

Works on real RAW files (.dng etc., through rawpy) or on a simulated mosaic made
from an ordinary photo, which is how my Lab 9 started.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

BLACK_LEVEL = 64
WHITE_LEVEL = 16383  # 14-bit sensor


@dataclass
class Raw:
    mosaic: np.ndarray          # HxW float32 sensor counts
    pattern: str = "RGGB"
    black: float = BLACK_LEVEL
    white: float = WHITE_LEVEL
    wb_gains: tuple = None      # camera's own white balance (from the RAW file), if known
    ccm: np.ndarray = None      # camera's colour matrix, if known
    meta: dict = field(default_factory=dict)


# ---- getting a raw image --------------------------------------------------------
def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def simulate_raw(rgb8, cast=(0.55, 1.0, 0.75), noise=0.004, seed=0):
    """Turn an ordinary 8-bit photo into a plausible RGGB sensor readout.

    Undo the display gamma (sensors count light linearly), apply a colour cast like
    a sensor under indoor light (green-heavy, red and blue weak), keep only one
    colour per pixel, add shot/read noise, and quantise to 14 bits above a black level.
    """
    rng = np.random.default_rng(seed)
    lin = srgb_to_linear(rgb8.astype(np.float32) / 255)
    lin = lin * np.array(cast, np.float32)
    h, w = (lin.shape[0] // 2) * 2, (lin.shape[1] // 2) * 2
    lin = lin[:h, :w]
    m = np.empty((h, w), np.float32)
    m[0::2, 0::2] = lin[0::2, 0::2, 0]
    m[0::2, 1::2] = lin[0::2, 1::2, 1]
    m[1::2, 0::2] = lin[1::2, 0::2, 1]
    m[1::2, 1::2] = lin[1::2, 1::2, 2]
    m = m + rng.normal(0, 1, m.shape).astype(np.float32) * np.sqrt(noise ** 2 + 0.002 * m)
    counts = np.clip(m, 0, 1) * (WHITE_LEVEL - BLACK_LEVEL) + BLACK_LEVEL
    return Raw(np.round(counts).astype(np.float32), meta={"source": "simulated from an 8-bit photo",
                                                            "true_cast": cast})


def load_raw(path):
    """Read a real RAW/DNG with rawpy (pip install rawpy)."""
    import rawpy
    with rawpy.imread(path) as r:
        pat = "".join("RGBG"[c] for c in r.raw_pattern.ravel())
        pat = pat.replace("G", "G")  # rawpy gives 0=R,1=G,2=B,3=G2
        mosaic = r.raw_image_visible.astype(np.float32)
        black = float(np.mean(r.black_level_per_channel))
        white = float(r.white_level)
        wb = r.camera_whitebalance[:3]
        wb = tuple(np.array(wb) / wb[1]) if wb[1] else None
        ccm = np.array(r.color_matrix)[:3, :3] if np.any(r.color_matrix) else None
    return Raw(mosaic, pat, black, white, wb, ccm, {"source": path})


# ---- 1. black level ----------------------------------------------------------------
def normalise(raw):
    return np.clip((raw.mosaic - raw.black) / (raw.white - raw.black), 0, 1).astype(np.float32)


# ---- 2. demosaic -------------------------------------------------------------------
def _masks(shape, pattern):
    h, w = shape
    m = {c: np.zeros((h, w), np.float32) for c in "RGB"}
    for i, c in enumerate(pattern):
        m[c][i // 2::2, i % 2::2] = 1
    return m


def demosaic_bilinear(mosaic, pattern="RGGB"):
    """My Lab 9 method: average the known neighbours of each colour (normalised convolution)."""
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    m = _masks(mosaic.shape, pattern)
    out = [cv2.filter2D(mosaic * m[c], -1, k) / (cv2.filter2D(m[c], -1, k) + 1e-8) for c in "RGB"]
    return np.clip(np.dstack(out), 0, 1)


def demosaic_malvar(mosaic, pattern="RGGB"):
    """Malvar-He-Cutler (2004) gradient-corrected linear demosaicing.

    Bilinear blurs edges and leaves colour fringes ("zipper"). Malvar adds a
    correction from the channel that *was* measured at that pixel: where green
    changes sharply, red and blue are assumed to change the same way.
    """
    f = lambda k: cv2.filter2D(mosaic, -1, np.array(k, np.float32) / 8, borderType=cv2.BORDER_REFLECT)
    G_at_RB = f([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]])
    RB_at_G_row = f([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]])
    RB_at_G_col = f([[0, 0, -1, 0, 0], [0, -1, 4, -1, 0], [.5, 0, 5, 0, .5], [0, -1, 4, -1, 0], [0, 0, -1, 0, 0]])
    RB_at_BR = f([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]])
    m = _masks(mosaic.shape, pattern)
    h, w = mosaic.shape
    rows = np.zeros((h, w), bool)
    # "red row": the row of the 2x2 tile that contains R
    r_idx = pattern.index("R")
    rows[r_idx // 2::2, :] = True
    R, G, B = mosaic * m["R"], mosaic * m["G"], mosaic * m["B"]
    G = np.where(m["G"] > 0, mosaic, G_at_RB)
    Gr = (m["G"] > 0) & rows       # green pixel on a red row
    Gb = (m["G"] > 0) & ~rows      # green pixel on a blue row
    R = np.where(m["R"] > 0, mosaic, np.where(Gr, RB_at_G_row, np.where(Gb, RB_at_G_col, RB_at_BR)))
    B = np.where(m["B"] > 0, mosaic, np.where(Gb, RB_at_G_row, np.where(Gr, RB_at_G_col, RB_at_BR)))
    return np.clip(np.dstack([R, G, B]), 0, 1).astype(np.float32)


DEMOSAIC = {"bilinear": demosaic_bilinear, "malvar": demosaic_malvar}


# ---- 3. white balance --------------------------------------------------------------
def gains_gray_world(rgb):
    """Assume the scene averages to grey (Lab 9)."""
    mean = rgb.reshape(-1, 3).mean(0)
    return mean[1] / mean


def gains_white_patch(rgb, pct=99):
    """Assume the brightest (non-clipped) things are white."""
    flat = rgb.reshape(-1, 3)
    ok = flat.max(1) < 0.98
    hi = np.percentile(flat[ok], pct, axis=0)
    return hi[1] / hi


def white_balance(rgb, gains):
    return np.clip(rgb * np.asarray(gains, np.float32), 0, 1)


# ---- 4/5. colour + tone ------------------------------------------------------------
def colour_correct(rgb, ccm):
    if ccm is None:
        return rgb
    return np.clip(rgb @ np.asarray(ccm, np.float32).T, 0, 1)


def tone(rgb, exposure=1.0, curve="srgb"):
    x = np.clip(rgb * exposure, 0, 1)
    if curve == "srgb":
        return linear_to_srgb(x)
    if curve == "gamma2.2":
        return x ** (1 / 2.2)
    return x


# ---- the whole pipeline ------------------------------------------------------------
STAGES = ["Raw mosaic", "Demosaiced", "White balanced", "Colour corrected", "Final (gamma)"]


def run(raw, demosaic="malvar", wb="gray_world", exposure=1.0, curve="srgb"):
    """Return {stage name: displayable float RGB image in [0,1]} plus the WB gains used."""
    out = {}
    m = normalise(raw)
    out["Raw mosaic"] = colourise_mosaic(m, raw.pattern)
    rgb = DEMOSAIC[demosaic](m, raw.pattern)
    out["Demosaiced"] = rgb
    if wb == "camera" and raw.wb_gains is not None:
        g = np.array(raw.wb_gains, np.float32)
    elif wb == "white_patch":
        g = gains_white_patch(rgb)
    elif wb == "none":
        g = np.ones(3, np.float32)
    else:
        g = gains_gray_world(rgb)
    rgb = white_balance(rgb, g)
    out["White balanced"] = rgb
    rgb = colour_correct(rgb, raw.ccm)
    out["Colour corrected"] = rgb
    out["Final (gamma)"] = tone(rgb, exposure, curve)
    return out, g


def colourise_mosaic(m, pattern="RGGB"):
    """Show the mosaic the way the sensor sees it: each pixel only in its own colour."""
    mk = _masks(m.shape, pattern)
    return np.dstack([m * mk[c] for c in "RGB"])


def to_uint8(rgb):
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---- quality numbers ---------------------------------------------------------------
def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else np.inf
