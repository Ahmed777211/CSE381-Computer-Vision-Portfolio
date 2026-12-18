# Build-Your-Own ISP

Every phone photo starts as something that doesn't look like a photo at all: a dark, green, single-colour-per-pixel grid of sensor counts. This project is a small camera image signal processor (ISP) that turns that raw data into a finished picture, plus a browser app that lets you step through it stage by stage.

![demo](assets/demo.gif)

## The pipeline

| Stage | What happens | How |
|---|---|---|
| 1. Black level | Raw counts (64–16383, 14-bit) become linear light in [0, 1] | subtract black level, divide by range |
| 2. Demosaic | Each pixel has only R, G or B; the other two are filled in | bilinear (my Lab 9) or Malvar-He-Cutler (2004) |
| 3. White balance | Removes the green/blue cast the sensor sees | gray-world or white-patch gains |
| 4. Colour correction | Camera RGB to display RGB | the camera's 3×3 matrix, for real RAW files |
| 5. Tone curve | Linear light to sRGB, brightened the way screens expect | the sRGB curve |

![stages](assets/stages.jpg)

## Results

A simulated RAW comes with the right answer attached (the clean image and the exact colour cast I applied), so every stage can be scored with numbers instead of by eye.

| Image | Bilinear demosaic | Malvar demosaic | OpenCV demosaic | White balance error, gray-world | White balance error, white-patch |
|---|---|---|---|---|---|
| Sharp test chart | 22.1 dB | **24.9 dB** | 22.6 dB | **0.65°** | 4.94° |
| My coin photo | **31.7 dB** | 30.7 dB | 31.4 dB | 1.81° | **1.80°** |
| My answer-sheet photo | 30.2 dB | **30.8 dB** | 30.2 dB | 1.98° | **1.38°** |

*Demosaicing is measured in PSNR against the clean image (higher is better). White balance is the angle between the estimated and true light colour (lower is better).*

What the numbers say:
- **Malvar wins clearly where there's fine detail** (+2.8 dB on the chart): it uses the green channel's edges to guide red and blue, so it doesn't blur or fringe like bilinear. On phone photos the gap mostly disappears, because a phone JPEG has already been demosaiced and smoothed once, so little fine detail is left to save.
- **No single white-balance method always wins.** Gray-world assumes the scene averages to grey, which suits the busy chart. White-patch assumes the brightest thing is white, which suits my photos with white paper in them.

![demosaicing](assets/demosaic_compare.png)
*Zoom on the sharp chart: bilinear blurs the star's spokes and the text; Malvar keeps them sharp.*

I checked my Malvar implementation against the `colour-demosaicing` library: the outputs match exactly.

## A small OpenCV trap

OpenCV names Bayer conversions after the **second** row of the pattern, so an RGGB sensor needs `COLOR_BayerBG2RGB`, not `BayerRG2RGB`. The wrong one swaps red and blue and scores about 21 dB instead of 31. My Lab 9 used `COLOR_BayerRG2BGR`, which is the same conversion as `BayerBG2RGB` with BGR output, so it happened to be right.

## How to run

```bash
cd 08-isp-demo
pip install -r requirements.txt
python app.py              # the interactive app at http://127.0.0.1:7860
python evaluate.py examples/coins.jpg examples/answer_sheet.jpg   # the results table
python make_figures.py     # regenerate the images in assets/
```

In the app, upload any photo (it gets turned into a simulated RAW) or a real `.dng` from a phone's Pro/RAW mode. Drag the stage slider, switch demosaicing and white-balance methods, and tick "zoom" to see the Bayer grid up close.

## How the RAW is simulated

A normal photo has been through an ISP already, so to fake a sensor readout I run it backwards:
1. Undo the sRGB curve to get back to linear light.
2. Multiply by a colour cast like a sensor under indoor light (R × 0.55, G × 1.0, B × 0.75).
3. Keep one colour per pixel in an RGGB grid.
4. Add shot and read noise.
5. Quantise to 14 bits above a black level of 64.

## What I learned

Lab 9 taught me the stages; measuring them taught me which details matter. A fancier demosaic only pays off when there's detail left to protect, and "better" white balance depends on what's in the scene. Having ground truth also caught things I'd never have seen by eye, like the red/blue swap from OpenCV's naming.

## Built with

Python · NumPy · OpenCV · Gradio. Builds on my CSE381 Lab 9 (mini-ISP), MSA University.
