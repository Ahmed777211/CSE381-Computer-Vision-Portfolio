# Panorama Stitcher

Four photos taken while turning on the spot, stitched into one wide image: SIFT features, a ratio test, RANSAC homographies, cylindrical projection, exposure matching and feathered blending.

![scene 1](assets/scene1.jpg)
![scene 2](assets/scene2.jpg)

## Results

Two scenes, 4 hand-held phone photos each:

| Scene | Photos used | Inlier matches per pair | Reprojection error per pair |
|---|---|---|---|
| 1 | **4 of 4** | 590 / 475 / 278 | 1.51 / 1.46 / 1.91 px |
| 2 | **4 of 4** | 436 / 197 / 207 | 1.05 / 2.05 / 2.18 px |

*Reprojection error: how far, on average, a matched point lands from its partner after warping. Under about 2 px is a good fit.*

![inputs](assets/scene1_inputs.jpg)

## Fixing my Lab 7 panorama

My Lab 7 "panorama" fitted a homography to only 4 of 32 matches, and that degenerate fit collapsed one photo into a single point. This version checks every pair before trusting it:
- at least 25 RANSAC inliers, and at least 20% of the ratio-test matches;
- the warped photo must stay convex, keep its orientation, and stay between 0.4× and 2.5× its original area.

A pair that fails is reported with the reason, and the photo is dropped instead of being allowed to ruin the panorama. On an earlier test, a third photo that barely overlapped was rejected exactly this way.

## Why cylindrical

Turning on the spot is a rotation. Stitching rotated photos onto a flat plane works for two photos, but each photo further out gets stretched more:

![planar vs cylindrical](assets/planar_vs_cylindrical.jpg)

With a flat projection my own sanity check rejected the outer photos in both scenes: they would have been stretched 2.5× to 3.6×. Projecting each photo onto a cylinder first makes neighbouring photos differ by almost a pure shift, so all 4 photos fit and nothing is stretched.

## How it works

1. **Cylindrical warp.** Each photo is projected onto a cylinder, using a focal length from the phone's field of view (about 60° across for a portrait photo).
2. **Match neighbours.** SIFT (4,000 features), Lowe's ratio test at 0.75, then a RANSAC homography with a 4 px threshold, followed by the sanity checks above.
3. **Chain** the homographies into the middle photo's frame, so distortion is spread evenly both ways.
4. **Exposure matching.** Each photo's brightness is matched to its neighbour's in their overlap. The phone changed exposure between shots: gains of 0.84–0.98.
5. **Feathered blend.** Each pixel is a weighted average, with weights growing with distance from each photo's edge, so seams fade out.
6. **Crop** the black border by shaving whichever edge has the most empty pixels.

## How to run

```bash
cd 03-panorama-stitcher
pip install -r requirements.txt
python stitch.py "data/scene1_*.jpeg" --out scene1.jpg
python stitch.py "data/scene1_*.jpeg" --planar --out scene1_flat.jpg   # flat projection, for comparison
```

## Limitations

- **Parallax.** The red planter in the foreground of scene 2 shows a slight double edge. It's close to the camera, and a hand-held phone doesn't turn exactly around its lens, so near and far objects shift by different amounts between photos and no single warp can line up both. Distant scenery is seamless.
- **Order matters.** Photos must be taken left to right. The stitcher chains neighbours and doesn't search for the order.

## Built with

Python · OpenCV · NumPy. Builds on my CSE381 Lab 6 (SIFT) and Lab 7 (homography), MSA University.
