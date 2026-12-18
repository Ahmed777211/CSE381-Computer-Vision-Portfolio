# Egyptian Coin Counter

Drop a handful of Egyptian coins on a sheet of paper, take one photo from above, and get back how many of each coin there are and what they add up to. It knows three coins: the bimetallic 1 EGP, the copper-coloured 1 EGP, and the brass 50 piastres.

![demo](assets/demo.gif)

## Result

On 13 phone photos with 122 coins (3 to 15 coins per photo, including two photos where coins touch), **every photo came out exactly right: 122/122 coins found and classified correctly, so every total was right too.**

## How it works

1. **Use the card as a ruler.** A 90 × 54 mm card lies in every photo. It's the largest dark quadrilateral, so a threshold and a 4-corner polygon fit find it.
2. **Get a true top-down view.** A homography maps the card's corners to a perfect 90 × 54 mm rectangle at 8 px/mm. That fixes the scale and any camera tilt in one step, so every coin can be measured in millimetres.
3. **Find the coins.** The Hough circle transform, limited to radii of 9–14.5 mm. Anything on the card is ignored, because the logo has round shapes in it too. Hough uses edge votes, not blobs, so coins that touch still come out as separate circles.
4. **Classify by colour, not size.** The obvious idea is size (1 EGP is 25 mm, 50 pt is 23 mm), but the measured diameters overlap too much to trust (right-hand plot below). Colour is far cleaner:
   - The **1 EGP** is bimetallic, and its silver outer ring has low saturation (59–84). Brass and copper coins are 134 or more.
   - **Copper** is redder than brass: hue 15–16 against 20–24.

![features](assets/features.png)

Both thresholds sit in the middle of wide empty gaps, which is why nothing was misclassified.

## How to run

```bash
cd 04-coin-counter
pip install -r requirements.txt
python count_coins.py data --evaluate
python count_coins.py data/6x1egp_3x50pt.jpeg       # a single photo
```

Annotated images are written to `results/`.

## Data

13 photos I took on plain paper with a 90 × 54 mm card for scale. Each file name is its ground truth: `4x1egp_2x1np_1x50pt.jpeg` means 4 × bimetallic 1 EGP, 2 × copper 1 EGP, 1 × 50 piastres, so 7.50 EGP in total. Files ending in `_touch` have coins pushed together.

## Limitations

- The colour thresholds come from these photos under one indoor light. A very warm or very cold light would shift hue and saturation, so a white-balance step (like the gray-world one from my ISP lab) would come first for outdoor use.
- Coins have to lie flat and not overlap. Touching is fine, stacked isn't.
- The card needs to be in the photo, though it can be anywhere and either way round.

## What I learned

I expected size to do the work and it didn't: a 2 mm difference is about 16 pixels at this scale, and Hough's radius estimate wanders by more than that. Plotting the features for every coin before writing any rules showed straight away that colour was the better signal.

## Built with

Python · OpenCV · NumPy · Matplotlib. CSE381 Computer Vision, MSA University.
