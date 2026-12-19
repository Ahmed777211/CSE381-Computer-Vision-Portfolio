---
title: Tomato Leaf Doctor
emoji: 🍅
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
---

# Tomato Leaf Doctor

Upload a photo of a tomato leaf and get the most likely of 10 classes: healthy, or one of 9 diseases and pests.

A MobileNetV2 (ImageNet) fine-tuned on PlantVillage tomato photos: **94.2% accuracy** on 3,190 test photos of leaves never seen in training.

Works best like the training photos: one leaf, centred, on a plain background. Field photos with soil, several leaves or harsh sun are much harder.

Code, evaluation and comparison with a classical colour + texture baseline: [github.com/Ahmed777211/cse381-computer-vision-portfolio](https://github.com/Ahmed777211/cse381-computer-vision-portfolio/tree/main/10-leaf-disease-classifier). CSE381 Computer Vision, MSA University.
