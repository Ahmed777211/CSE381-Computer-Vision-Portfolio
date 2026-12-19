# Ring-Road Lane Detector

Finds the lane I'm driving in from ordinary dashcam-style phone video, using only classical computer vision: colour thresholds, Hough lines and a little geometry. No neural network, so every decision can be audited line by line.

![demo](assets/demo.gif)

The annotated full-length clips are in [`results/`](results/). In them, solid yellow is a boundary seen in that frame, dashed blue is one inferred from the remembered lane width, and green is the lane.

## Results

Three clips I filmed in Dubai (about 45 s each, 4,091 frames): two mostly highway, one city streets.

**Audit by eye.** In 20 evenly spaced frames per clip, does every boundary drawn as *detected* actually sit on a lane marking?

| Clip | Road | Correct | No lane shown | Wrong |
|---|---|---|---|---|
| 1 | Sheikh Zayed Rd, highway | **20/20** | 0 | 0 |
| 2 | highway → city | **17/20** | 2 (rain on the windscreen, chevron area) | 1 |
| 3 | city streets, turns | 6/20 | 4 | 10 |

**Automatic statistics** (every frame):

| Clip | A boundary seen | Lane shown | Jitter of the boundary |
|---|---|---|---|
| 1 | 95% | 99% | 0.9 px/frame |
| 2 | 79% | 92% | 1.2 px/frame |
| 3 | 39% | 73% | — |

The audit pictures are in `assets/audit_clip*.jpg`.

**On highways it works:** 37 of 40 audited frames are right, and it holds through lane changes, overpasses, a tunnel and traffic. **On city streets it doesn't, and the failures are informative.** With few painted lines, the brightest straight edges left are kerbs, the top of a concrete barrier and crosswalk stripes, and it locks onto those. That's the fundamental limit of "bright straight lines that point at the horizon".

![city failures](assets/audit_clip3.jpg)

## How it works

**Calibrating each clip** (no hand-tuned coordinates):
1. **Hood.** The car's hood sits in the same place in every frame, so its top edge is the horizontal edge that survives averaging edges over 60 frames. Everything below it is ignored.
2. **Vanishing point.** Long lane-paint lines from the first 8 seconds are intersected pairwise, and the median intersection is where the road goes. The road region of interest is a trapezoid from the hood up toward it.

**Every frame:**
1. **Paint mask.** Lane paint is brighter than the asphalt and unsaturated (white), or yellow. The threshold is *relative* to the asphalt's median brightness, because under an overcast sky the paint read only about 140 against asphalt at 100. A fixed threshold, and even Canny on the raw frame, found nothing.
2. **Drop non-paint blobs.** Anything wide and solid (a white car, a sign) is removed.
3. **Stack 10 frames.** As the car drives forward each dash slides down the image, so OR-ing the last 10 masks turns dashed lines into solid ones, which Hough finds easily.
4. **Hough segments.** Keep only those pointing at the vanishing point.
5. **Pick my lane's two boundaries.** Use the nearest line crossing the bottom of the road area left of the car, and the nearest right of it. The textbook "left = negative slope" rule failed here: my phone pointed noticeably right of the road (vanishing point at x = 93 of 576), so both boundaries often lean the same way.
6. **Track over time.** Smoothing, rejection of impossible jumps, and coasting for up to 12 frames. When only one side is visible, the other is inferred from the median lane width of recent frames and drawn dashed, so it's never mistaken for a detection.
7. **Drift warning,** relative to the car's *usual* position in the lane (learned in a first pass) rather than the image centre, because a phone on a dashboard is never exactly at the car's centre.

## How to run

```bash
cd 02-lane-detector
pip install -r requirements.txt
python run.py my_drive.mp4 --out my_drive_lanes.mp4   # annotated video + statistics
python audit.py my_drive.mp4 c1                       # 20-frame audit sheet
```

The raw clips aren't in the repo. Other cars' number plates are readable at full resolution, so only the low-resolution annotated versions are included.

## What I learned

The textbook pipeline (Canny → Hough → split by slope) failed on my own footage at three separate steps: overcast light, dashed lines and a yawed camera. The fixes all came from looking at *why* a step failed on real frames. A relative threshold handled the light, stacking frames handled the dashes, and the side-of-car rule handled the yaw. Auditing by eye also kept the numbers honest: "a lane was drawn in 73% of frames" sounds fine for clip 3 until you look and see that most of those lanes are on kerbs.

## Built with

Python · OpenCV · NumPy. Builds on my CSE381 Lab 4 lane detector, MSA University.
