"""Read a photographed page of handwritten Arabic letters with the trained CNN.

    python read_sheet.py data/my_handwriting.jpeg
    python read_sheet.py data/my_handwriting.jpeg --expected   # my page: two alphabets in AHCD order

Writes results/sheet_read.png (each letter boxed with the model's guess).
"""
import argparse
import os

import cv2
import numpy as np

from data import ARABIC, CLASSES
from sheet import find_letters, to_ahcd

# My page has the alphabet twice: rows of 9, 9, 9 letters in AHCD order, then a
# short row with lam-alef, hamza and yeh. Lam-alef and hamza are not AHCD classes.
EXPECTED_ROWS = [CLASSES[0:9], CLASSES[9:18], CLASSES[18:27], ["lam-alef", "hamza", "yeh"]] * 2


def read(img, model):
    rows, ink = find_letters(img)
    boxes = [b for r in rows for b in r]
    tiles = np.stack([to_ahcd(ink, b) for b in boxes]).astype(np.float32)[..., None] / 255
    probs = model.predict(tiles, verbose=0)
    return rows, boxes, probs, tiles


def draw(img, boxes, probs, truth=None):
    from PIL import Image, ImageDraw, ImageFont
    vis = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(vis)
    font = None
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if os.path.exists(path):
            font = ImageFont.truetype(path, 22)
            break
    for i, (b, p) in enumerate(zip(boxes, probs)):
        x, y, w, h = map(int, b)
        k = int(p.argmax())
        t = truth[i] if truth else None
        if t is None or t not in CLASSES:
            col = (120, 120, 120)
        else:
            col = (30, 150, 30) if CLASSES[k] == t else (210, 40, 40)
        d.rectangle([x - 4, y - 4, x + w + 4, y + h + 4], outline=col, width=3)
        d.text((x + w / 2, y + h + 8), ARABIC[k], fill=col, font=font, anchor="mt")
    return cv2.cvtColor(np.array(vis), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="models/arabic_cnn.keras")
    ap.add_argument("--expected", action="store_true", help="score against my page's known layout")
    args = ap.parse_args()

    import tensorflow as tf
    model = tf.keras.models.load_model(args.model)
    img = cv2.imread(args.image)
    rows, boxes, probs, tiles = read(img, model)
    truth = None
    if args.expected:
        if [len(r) for r in rows] != [len(r) for r in EXPECTED_ROWS]:
            raise SystemExit(f"found rows of {[len(r) for r in rows]}, expected {[len(r) for r in EXPECTED_ROWS]}")
        truth = [t for r in EXPECTED_ROWS for t in r]
        scored = [(t, CLASSES[int(p.argmax())]) for t, p in zip(truth, probs) if t in CLASSES]
        right = sum(t == g for t, g in scored)
        print(f"Letters read correctly: {right}/{len(scored)} ({right / len(scored):.0%})")
        for t, g in scored:
            if t != g:
                print(f"  wrote {t:6} ({ARABIC[CLASSES.index(t)]})  ->  read as {g} ({ARABIC[CLASSES.index(g)]})")
    os.makedirs("results", exist_ok=True)
    cv2.imwrite("results/sheet_read.png", draw(img, boxes, probs, truth))
    np.save("results/sheet_tiles.npy", tiles)
    print("wrote results/sheet_read.png")


if __name__ == "__main__":
    main()
