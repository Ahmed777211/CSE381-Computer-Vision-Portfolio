"""assets/: pipeline GIF, stage strip, demosaicing comparison."""
import cv2
import imageio.v2 as imageio
import numpy as np
from evaluate import test_chart
from isp import DEMOSAIC, STAGES, normalise, run, simulate_raw, to_uint8

rgb = cv2.cvtColor(cv2.imread("examples/coins.jpg"), cv2.COLOR_BGR2RGB)
out, g = run(simulate_raw(rgb))


def label(img, text, W=480):
    s = W / img.shape[1]
    img = cv2.resize(img, (W, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    bar = np.full((44, W, 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


frames = []
for i, name in enumerate(STAGES):
    if name == "Colour corrected":
        continue  # identical to white balanced for a simulated RAW (no camera matrix)
    im = out[name]
    if name == "Raw mosaic":
        im = np.clip(im * 2.5, 0, 1)
    frames.append(label(to_uint8(im), f"{len(frames) + 1}. {name}"))
# a zoom on the raw mosaic shows the colour grid
h, w = out["Raw mosaic"].shape[:2]
z = to_uint8(np.clip(out["Raw mosaic"][h // 2 - 40:h // 2 + 40, w // 2 - 30:w // 2 + 30] * 2.5, 0, 1))
frames.insert(1, label(cv2.resize(z, (z.shape[1] * 8, z.shape[0] * 8), interpolation=cv2.INTER_NEAREST),
                       "1b. Raw, zoomed: the RGGB grid"))
H = max(f.shape[0] for f in frames)
frames = [np.vstack([f, np.full((H - f.shape[0], f.shape[1], 3), 255, np.uint8)]) for f in frames]
imageio.mimsave("assets/demo.gif", frames, duration=[1.4, 1.6, 1.4, 1.4, 3.0], loop=0)
cv2.imwrite("assets/stages.jpg", cv2.cvtColor(np.hstack(frames), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

# demosaicing on the sharp chart: zoom into the star and the text
chart = test_chart()
m = normalise(simulate_raw(chart, noise=0.0))
tiles = []
for title, img in [("original", chart.astype(np.float32) / 255),
                   ("bilinear (my Lab 9)", None), ("Malvar-He-Cutler", None)]:
    if img is None:
        key = "bilinear" if "bilinear" in title else "malvar"
        img, _ = run(simulate_raw(chart, noise=0.0), demosaic=key)
        img = img["Final (gamma)"]
    u8 = to_uint8(img)
    star = u8[150:330, 150:330]
    text = u8[540:640, 20:200]
    crop = np.vstack([cv2.resize(star, (360, 360), interpolation=cv2.INTER_NEAREST),
                      cv2.resize(text, (360, 200), interpolation=cv2.INTER_NEAREST)])
    tiles.append(label(crop, title, W=360))
cv2.imwrite("assets/demosaic_compare.png", cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
print("ok")
