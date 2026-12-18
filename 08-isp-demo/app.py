"""Build-Your-Own-ISP: step through a camera's processing pipeline in the browser.

    pip install gradio            (and rawpy, to open real .dng files)
    python app.py                 # opens http://127.0.0.1:7860

Upload an ordinary photo (it is turned into a simulated sensor readout) or a real
RAW/DNG file. Move the slider to walk through the stages.
"""
import cv2
import gradio as gr
import numpy as np

from isp import STAGES, load_raw, run, simulate_raw, to_uint8

EXAMPLES = ["examples/coins.jpg", "examples/answer_sheet.jpg"]


def _load(path):
    if path is None:
        return None
    if path.lower().endswith((".dng", ".nef", ".cr2", ".cr3", ".arw", ".raf", ".orf", ".rw2")):
        return load_raw(path)
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    s = 1400 / max(rgb.shape[:2])
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return simulate_raw(rgb)


def process(path, stage, demosaic, wb, exposure, zoom):
    raw = _load(path)
    if raw is None:
        return None, "Upload a photo or a RAW file."
    out, gains = run(raw, demosaic=demosaic, wb=wb, exposure=exposure)
    name = STAGES[int(stage)]
    img = out[name]
    if name == "Raw mosaic":
        img = np.clip(img * 2.5, 0, 1)  # the raw data is dark and linear; brighten it so it's visible
    img = to_uint8(img)
    if zoom:  # a 4x crop from the centre shows the Bayer pattern and demosaic artefacts
        h, w = img.shape[:2]
        c = img[h // 2 - h // 10:h // 2 + h // 10, w // 2 - w // 10:w // 2 + w // 10]
        img = cv2.resize(c, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    note = {
        "Raw mosaic": "What the sensor records: one colour per pixel in an RGGB grid, linear and dark.",
        "Demosaiced": "Each pixel's two missing colours are estimated from its neighbours.",
        "White balanced": f"Channel gains R {gains[0]:.2f}, G {gains[1]:.2f}, B {gains[2]:.2f} remove the colour cast.",
        "Colour corrected": "Camera colours mapped to display colours (needs the camera's matrix, so only for real RAW files).",
        "Final (gamma)": "The sRGB tone curve brightens the dark linear data the way screens expect.",
    }[name]
    return img, f"**{int(stage) + 1}/5 · {name}.** {note}  ({raw.meta.get('source', '')})"


with gr.Blocks(title="Build-Your-Own ISP") as demo:
    gr.Markdown("## Build-Your-Own ISP\nWatch a photo being made from raw sensor data, one stage at a time.")
    with gr.Row():
        with gr.Column(scale=1):
            f = gr.File(label="Photo (JPG/PNG) or RAW (DNG…)", type="filepath")
            stage = gr.Slider(0, 4, value=4, step=1, label="Stage: 0 raw → 4 final")
            dm = gr.Radio(["bilinear", "malvar"], value="malvar", label="Demosaicing")
            wb = gr.Radio(["gray_world", "white_patch", "camera", "none"], value="gray_world", label="White balance")
            ex = gr.Slider(0.5, 3, value=1.0, step=0.1, label="Exposure")
            zoom = gr.Checkbox(label="Zoom 4x into the centre")
            gr.Examples(EXAMPLES, inputs=f)
        with gr.Column(scale=2):
            out = gr.Image(label="Output")
            txt = gr.Markdown()
    for c in (f, stage, dm, wb, ex, zoom):
        c.change(process, [f, stage, dm, wb, ex, zoom], [out, txt])

if __name__ == "__main__":
    demo.launch()
