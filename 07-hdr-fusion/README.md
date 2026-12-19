# HDR Fusion for Harsh Light

Low sun throws the scene into extremes: the sky and the sunlit buildings are bright, the trees in front are in deep shade. One photo can't hold both. This project merges a bracket of three phone photos into one image that does.

![demo](assets/demo.gif)

## Results

Three hand-held phone photos of the view from my balcony at golden hour:

![inputs](assets/inputs.jpg)
![results](assets/results.jpg)

| Image | Blown highlights | Crushed shadows | Local contrast |
|---|---|---|---|
| dark input | 0.00% | 42.2% | 2.9 |
| normal input | 0.00% | 0.45% | 10.7 |
| "bright" input | 0.02% | 0.43% | 11.8 |
| exposure fusion | 0.00% | 1.5% | 10.9 |
| **HDR merge + tone map** | **0.00%** | **0.00%** | 9.6 |

The merged radiance map covers **9.0 stops** of dynamic range: from the 1st to the 99th percentile of brightness, the bright end is about 500 times the dark end. The tone-mapped result keeps every pixel inside the usable range, with deeper sky colour and lifted shadow detail in the trees.

*Blown = pixels at 250 or above, crushed = 5 or below, local contrast = mean standard deviation in 9×9 windows.*

## Two things that went wrong, and the fixes

### 1. Phones don't take the exposures you ask for

My first true-HDR merge (Debevec & Malik) assumed the bracket was −2, 0, +2 EV and produced psychedelic colours:

![debevec](assets/debevec_fail.jpg)

So I measured instead of assuming. For pixels that are well exposed in two frames, the ratio of their linear brightness *is* the exposure ratio. The real bracket was **−2.8, 0, +0.2 EV**: the phone darkened the first shot more than asked and barely brightened the third. With wrong exposures, Debevec's camera-curve fit has to bend each colour channel differently to make the numbers agree, hence the false colours.

My merge uses the measured exposures and the standard sRGB curve as the camera response (a phone JPEG is already sRGB). It undoes the curve, divides each photo by its exposure, and averages with weights that trust mid-tones and ignore near-black and near-white pixels. That gives the result above.

### 2. Hand-held photos rotate, not just shift

The standard HDR aligner, median threshold bitmaps, corrects only a shift. Between my shots the phone also rotated slightly and moved forward (1–2% scale):

| Alignment | Mean edge offset between frames |
|---|---|
| none | 1.54 px |
| shift only (MTB) | 1.92 px, *worse than nothing* |
| **SIFT homography on contrast-equalised frames** | **0.55 px** |

![ghosting](assets/ghosting.jpg)

To match a dark frame with a bright one, features are found on contrast-equalised (CLAHE) copies, where both show the same structure.

## How to run

```bash
cd 07-hdr-fusion
pip install -r requirements.txt
python run_hdr.py data/dark.jpeg data/normal.jpeg data/bright.jpeg --out results
```

This writes `fusion.jpg`, `hdr.jpg`, the radiance map `radiance.hdr` and `metrics.json`. Any number of photos works, in any order: they're sorted by brightness.

## How it works

1. **Sort** the photos by brightness and use the middle one as the reference.
2. **Align** each to the reference with a SIFT + RANSAC homography on CLAHE-equalised copies, then crop to the area all frames cover.
3. **Two outputs:**
   - **Exposure fusion** (Mertens 2007): blends the best-exposed, most saturated, most contrasty parts of each photo directly. Needs no exposure values.
   - **HDR merge:** measure the exposures, merge to linear radiance, then apply Reinhard's global tone map on luminance, keeping colours as ratios so hues don't shift.

## What I'd do differently

The "bright" frame was only +0.2 EV, so the shadows gained less than they could have. With a real +2 EV frame the trees would come out noticeably brighter. On a phone that means a manual/Pro mode, or saving RAW so the camera's own processing can't undo the bracket.

## Built with

Python · OpenCV · NumPy. Builds on the linearisation and gamma from my CSE381 Lab 9, MSA University.
