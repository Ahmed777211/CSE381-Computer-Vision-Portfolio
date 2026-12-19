# Dashcam Video Stabiliser

*Extra project, built on the motion-estimation lab (Lucas–Kanade optical flow).*

Removes jolts and wobble from phone dashcam footage while keeping the real motion of the drive: forward movement, lane changes and turns. It runs on the same three clips as my [lane detector](../02-lane-detector/).

![shake](assets/shake.png)

[`results/clip1_side_by_side.mp4`](results/clip1_side_by_side.mp4) shows the original and the stabilised clip side by side (first 20 s).

## Results

**On a test with a known answer:** a still frame shaken by a random walk of shifts and small rotations has its motion estimated to within **0.05 px** per frame, and **92% of the shake is removed** (3.87 → 0.30 px per frame). Run it yourself with `python test_synthetic.py <video>`.

**On my clips,** measured identically on the original and stabilised videos (same estimator, same crop):

| Clip | Shake as filmed | Stabilised | Change |
|---|---|---|---|
| 1 Highway | 4.19 px | 2.69 px | **−36%** |
| 2 Highway → city | 4.61 px | 3.32 px | **−28%** |
| 3 City, many turns | 4.09 px | 3.91 px | −4% |

*Shake = RMS of the camera's motion after subtracting its smooth trend (±20 frames).*

The gains are modest for a simple reason: the phone already stabilises video electronically while recording, so most of the shake was gone before this code ran. What's left are the sudden jolts, like the one at 8.5 s in clip 1 (above), which drops from 45 px to 16 px. Clip 3 barely improves because nearly all its motion is real turning, which the stabiliser is supposed to keep.

## How it works

1. **Track distant scenery only.** Shi–Tomasi corners in the upper middle of the frame (skyline, far buildings), tracked with pyramidal Lucas–Kanade. Nearby road and cars stream past at different speeds as the car drives forward (parallax); a single camera transform can't explain them, and my first version mistook that streaming for shake and made the video *worse*.
2. **One camera motion per frame.** A similarity fit (shift + rotation) with RANSAC, so other moving cars are outliers.
3. **Path, smooth path, correction.** Summing the per-frame motions gives the camera's path. A ±20-frame moving average gives the path a steady camera would follow. Each frame is warped by the difference, with a slight 12% zoom to hide the moving edges.

## Two bugs worth knowing about

My first versions made the clips shakier. The synthetic test caught two bugs that real footage hid:
- **Rotation centre.** OpenCV's fitted transform rotates about the image *corner*, but the correction rotated about the *centre*. Every small rotation leaked into the shift as a spurious jump of a pixel or two. The fix is to measure the shift of the image centre.
- **Rotation direction.** `getRotationMatrix2D` turns the opposite way to an angle read from a fitted transform's matrix, so the correction needs a minus sign.

## How to run

```bash
cd 12-dashcam-stabilizer
pip install -r requirements.txt
python run.py my_drive.mp4 side_by_side.mp4   # stabilise, writes original | stabilised
python measure.py my_drive.mp4                # the shake numbers above
python test_synthetic.py my_drive.mp4         # the known-answer test
```

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
