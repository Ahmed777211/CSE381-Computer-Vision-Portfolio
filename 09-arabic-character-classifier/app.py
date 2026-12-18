"""Draw an Arabic letter, see what the CNN thinks it is.

    pip install gradio
    python app.py            # opens http://127.0.0.1:7860
"""
import cv2
import gradio as gr
import numpy as np
import tensorflow as tf

from data import ARABIC, CLASSES
from sheet import to_ahcd

model = tf.keras.models.load_model("models/arabic_cnn.keras")


def _to_gray(sketch):
    """Gradio's sketchpad gives a dict with a composite RGBA image."""
    im = sketch["composite"] if isinstance(sketch, dict) else sketch
    im = np.asarray(im)
    if im.ndim == 3 and im.shape[2] == 4:
        alpha = im[..., 3:4].astype(np.float32) / 255
        rgb = im[..., :3].astype(np.float32) * alpha + 255 * (1 - alpha)
        im = rgb.astype(np.uint8)
    return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) if im.ndim == 3 else im


def predict(sketch, photo):
    src = photo if photo is not None else sketch
    if src is None:
        return {}, None
    gray = _to_gray(src)
    ink = (gray < 128).astype(np.uint8) * 255
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return {}, None
    box = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    # a finger or mouse stroke is thicker than a pen: thin it to the size AHCD expects
    scale = max(box[2], box[3]) / 18
    k = max(1, int(round(scale * 0.6)))
    ink = cv2.erode(ink, np.ones((k, k), np.uint8)) if k > 2 else ink
    tile = to_ahcd(ink, box)
    p = model.predict(tile[None, ..., None].astype(np.float32) / 255, verbose=0)[0]
    top = np.argsort(p)[::-1][:5]
    return {f"{ARABIC[i]}  {CLASSES[i]}": float(p[i]) for i in top}, cv2.resize(tile, (128, 128), interpolation=cv2.INTER_NEAREST)


with gr.Blocks(title="Arabic letter reader") as demo:
    gr.Markdown("## Arabic handwritten letter reader\nDraw one letter (isolated form), or upload a photo of one letter written in dark pen on white paper.")
    with gr.Row():
        with gr.Column():
            pad = gr.Sketchpad(label="Draw a letter", type="numpy",
                               brush=gr.Brush(default_size=10, colors=["#000000"], color_mode="fixed"))
            photo = gr.Image(label="...or upload a photo", type="numpy")
            btn = gr.Button("Read it", variant="primary")
        with gr.Column():
            out = gr.Label(label="Top 5 guesses", num_top_classes=5)
            seen = gr.Image(label="What the model sees (32x32)")
    btn.click(predict, [pad, photo], [out, seen])

if __name__ == "__main__":
    demo.launch()
