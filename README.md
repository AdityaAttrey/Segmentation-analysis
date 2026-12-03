# Automated Segmentation and Separation of Touching Cavitation Bubbles in High-Speed Imagery

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/cavitation-bubble-segmentation/blob/main/notebooks/03_inference_and_separation_colab.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight, two-stage deep learning and watershed pipeline for segmenting multi-scale cavitation bubbles and separating touching bubble clusters in background-subtracted high-speed video. The entire model trains in **under 45 minutes on a free-tier NVIDIA T4 GPU** (Google Colab) using only 167 training frames (69 hand-annotated + 98 automatically labelled).

![Qualitative Comparison](assets/fig6_qualitative_comparison_grid.png)

---

## Key Results (15 Held-Out Test Frames)

| Metric | Value | 95% Bootstrap CI |
| :--- | :---: | :---: |
| **Pixel IoU** (at cut-off $p > 0.55$) | **0.946** | 0.939 – 0.952 |
| **Pixel Precision** | **0.967** | 0.962 – 0.972 |
| **Pixel Recall** | **0.978** | 0.968 – 0.984 |
| **Reference Regions Found** | **97.8%** | 96.8% – 98.4% |
| **Small Bubbles ($<30\text{ px}$) Found** | **94.2%** | 92.1% – 95.7% |
| **Equivalent-Diameter Agreement ($R^2$)** | **0.768** | vs. 0.671 (Thresholding) |

* **Touching-bubble separation ($h = 0.5\text{ px}$):** Resolves touching clusters with 11.6% of touching pairs left merged and 15.1% of single bubbles over-cut on the test set (6.9% over-cut / 5.8% merged on validation).
* **Comparison on 30 unseen frames:** Detects **+8.3 more objects/frame** (95% CI: 4.4 – 12.4) than a classical noise-adaptive hysteresis thresholding baseline (higher in 23/30 frames).

---

## How the Pipeline Works

![Pipeline and U-Net Architecture](assets/fig1_pipeline_and_unet_architecture.png)

1. **Resolution-Preserving Segmentation (Stage 1):**
   * Each $1280 \times 320\text{ px}$ background-subtracted frame is **upsampled $\times 2$** (bicubic interpolation) so that tiny 3-pixel bubbles remain several pixels wide inside the network.
   * A **U-Net with an ImageNet-pretrained ResNet-34 encoder** (~24M parameters, via `segmentation_models_pytorch`) predicts a per-pixel bubble probability map.
   * The probability map is **downsampled back** to $1280 \times 320\text{ px}$ via area averaging and binarized at the validation-selected cut-off **$p > 0.55$**.
2. **Touching-Bubble Separation (Stage 2):**
   * A Euclidean distance transform (EDT) is computed on the binary mask and smoothed with a Gaussian filter ($\sigma = 1\text{ px}$).
   * **$h$-maxima** ($h = 0.5\text{ px}$) serve as seed markers (with a fallback maximum for any unmarked connected component so no bubble is lost).
   * A **marker-controlled watershed** floods the inverted distance map, and 1-pixel dividing lines are cleared between neighboring regions to guarantee separation under 8-connectivity.
3. **Per-Bubble Quantification:**
   * Connected components are extracted to export per-bubble centroid $(x, y)$, projected area ($A$, in px), and area-equivalent diameter ($d_{\text{eq}} = 2\sqrt{A/\pi}$) to CSV.

---

## Repository Structure

```text
cavitation-bubble-segmentation/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── assets/
│   ├── fig1_pipeline_and_unet_architecture.png
│   └── fig6_qualitative_comparison_grid.png
├── demo/
│   └── sample_frames/
│       ├── frame_0247.png
│       ├── frame_0293.png
│       └── frame_0488.png
├── notebooks/
│   ├── 01_auto_label_colab.ipynb                 # Noise-adaptive thresholding baseline & auto-labeling
│   ├── 02_train_unet_v2_colab.ipynb              # ResNet-34 U-Net training (Weighted BCE + Tversky)
│   ├── 03_inference_and_separation_colab.ipynb   # End-to-end inference, watershed separation & CSV export
│   ├── 04_evaluation_and_paper_stats.ipynb       # Test-set metrics, bootstrap CIs & 30-frame comparison
│   └── 05_bubble_size_comparison.ipynb           # BSD histograms & per-bubble size error analysis
└── src/
    └── run_eval.py                               # Standalone watershed separation & h-parameter sweep
