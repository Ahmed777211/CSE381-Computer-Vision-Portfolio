# CSE381 Computer Vision Portfolio

Computer vision projects I built for CSE381/CSE5635 Computer Vision at MSA University (Fall 2026). They go from classic geometry (homographies, Hough transforms, RANSAC) through camera pipelines to deep learning classifiers. Every project runs on its own, has a README with how to run it, and reports a measured result.

Every project has its own README with how to run it, measured results, and what went wrong along the way. Projects 1–10 are from the course's capstone catalog; 11 and 12 are extras.

| # | Project | The problem | Main techniques | Status |
|---|---------|-------------|-----------------|--------|
| 1 | [Document & ID Scanner](01-document-scanner/) | Turn an angled phone photo of a page into a flat, clean scan | Lab colour + GrabCut segmentation, homography, shadow removal | ✅ 12/12 pages, 0.4 mm mean distortion |
| 2 | [Ring-Road Lane Detector](02-lane-detector/) | Find lane markings in dashcam video, with logic you can audit line by line | Auto-calibrated ROI, paint mask, frame stacking, Hough, tracking | ✅ 37/40 audited highway frames correct |
| 3 | [Panorama Stitcher](03-panorama-stitcher/) | Stitch several overlapping photos into one wide image | SIFT, RANSAC with sanity checks, cylindrical projection, exposure matching | ✅ 2 scenes, 4/4 photos each, ≤2.2 px error |
| 4 | [Egyptian Coin Counter](04-coin-counter/) | Count coins in one photo and total their value | Homography to metric view, Hough circles, colour features | ✅ 122/122 coins correct |
| 5 | [Bubble-Sheet Exam Grader](05-bubble-sheet-grader/) | Grade photographed multiple-choice sheets | Homography, thresholding, template verification | ✅ 220/220 answers correct on real photos |
| 6 | [Leaf Disease Severity](06-leaf-severity/) | Measure what share of a leaf is damaged, not just which disease | Lab chroma segmentation, hue rules, morphology, known-answer test | ✅ 3.2-point error on known lesions, AUC 0.93 for early blight |
| 7 | [HDR Fusion for Harsh Light](07-hdr-fusion/) | Recover detail in both bright sun and deep shadow | Homography alignment, measured exposures, linear merge, tone mapping | ✅ 9 stops, 0% clipped |
| 8 | [Build-Your-Own ISP](08-isp-demo/) | Show each step a camera takes from raw sensor data to a photo | Bilinear vs Malvar demosaicing, white balance, sRGB, Gradio app | ✅ +2.8 dB with Malvar, WB within 0.65° |
| 9 | [Arabic Character Classifier](09-arabic-character-classifier/) | Recognise handwritten Arabic letters | kNN / HOG+SVM baselines vs CNN, real-handwriting test | ✅ 97.3% on AHCD, 82% on my handwriting |
| 10 | [Leaf Disease Classifier](10-leaf-disease-classifier/) | Diagnose crop leaf diseases from a photo | Colour+LBP features + SVM vs fine-tuned MobileNetV2, leaf-grouped split | ✅ 94.2% on 10 classes |
| 11 | [Medical X-ray Screening](11-medical-xray-screening/) *(extra)* | COVID-19 vs other pneumonia, and checking what the model really looks at | Patient-grouped CV, HOG vs CNN, shortcut tests, occlusion maps | ✅ Best 0.69 bal. acc; shortcuts exposed |
| 12 | [Dashcam Stabiliser](12-dashcam-stabilizer/) *(extra)* | Remove jolts from phone dashcam video, keep the real driving motion | Lucas–Kanade optical flow, RANSAC similarity, path smoothing | ✅ 92% on a known-answer test, −36% shake on clip 1 |

## Running a project

```bash
git clone https://github.com/Ahmed777211/CSE381-Computer-Vision-Portfolio
cd CSE381-Computer-Vision-Portfolio/<project-folder>
pip install -r requirements.txt
```

Then follow that project's README. Python 3.10+.

## About

Ahmed Elsayed, final-year student at MSA University.
Course instructor: Prof. Ghada Abdelhady. TA: Eng. Youmna Ahmed.
