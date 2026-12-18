"""Tomato leaf doctor: upload a leaf photo, get the likely disease.

    pip install gradio
    python app.py        # http://127.0.0.1:7860
"""
import cv2
import gradio as gr
import numpy as np
import tensorflow as tf

MODEL = "models/leaf_mobilenetv2_finetuned.keras"
CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria leaf spot",
           "Spider mites", "Target spot", "Yellow leaf curl virus", "Mosaic virus", "Healthy"]
model = tf.keras.models.load_model(MODEL)


def predict(img):
    if img is None:
        return {}
    h, w = img.shape[:2]
    s = min(h, w)                                   # centre square, like the training photos
    img = img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    x = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)[None]
    p = model.predict(x, verbose=0)[0]
    return {CLASSES[i]: float(p[i]) for i in np.argsort(p)[::-1][:5]}


demo = gr.Interface(predict, gr.Image(type="numpy", label="Tomato leaf photo"),
                    gr.Label(num_top_classes=5, label="Diagnosis"),
                    title="Tomato leaf doctor",
                    description="One leaf, centred, on a plain background works best (that's what it learned from).",
                    examples=[["examples/early_blight.jpg"], ["examples/healthy.jpg"], ["examples/yellow_leaf_curl.jpg"]])

if __name__ == "__main__":
    demo.launch()
