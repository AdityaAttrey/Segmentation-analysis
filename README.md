# Automated Segmentation and Separation of Touching Cavitation Bubbles in High-Speed Imagery

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/cavitation-bubble-segmentation/blob/main/notebooks/03_inference_and_separation_colab.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight, two-stage deep learning and watershed pipeline for segmenting multi-scale cavitation bubbles and separating touching bubble clusters in background-subtracted high-speed video. The entire model trains in **under 45 minutes on a free-tier NVIDIA T4 GPU** (Google Colab) using only 167 training frames (69 hand-annotated + 98 automatically labelled).

![Qualitative Comparison](assets/qualitative_comparison.png)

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

![Pipeline and U-Net Architecture](assets/pipeline_architecture.png)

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
    └── run_eval.py                               # Standalone watershed separation & h-parameter sweep.
```
---

## Quickstart

### Option 1: Run in Google Colab (Recommended)
1. Click the **Open in Colab** badge at the top of this page to open `notebooks/03_inference_and_separation_colab.ipynb`.
2. Download the pretrained model weights from the [**v1.0 GitHub Release**](https://github.com/<your-username>/cavitation-bubble-segmentation/releases/tag/v1.0) (or let the notebook fetch them).
3. Run all cells to segment the included sample frames in `demo/sample_frames/` and generate color-coded overlays plus per-bubble CSV statistics.

### Option 2: Local Installation

```bash
git clone https://github.com/<your-username>/cavitation-bubble-segmentation.git
cd cavitation-bubble-segmentation

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the trained weights (`best_model.pth`) from the [Releases](https://github.com/<your-username>/cavitation-bubble-segmentation/releases) page and place them in a `weights/` directory.

### Minimal Inference Example

```python
import cv2
import numpy as np
from src.run_eval import split_touching

# 1. Enlarge x2, run ResNet-34 U-Net, shrink back to 1280x320
prob = predict_prob(frame_rgb)

# 2. Threshold at validation-selected cut-off
mask = (prob > 0.55).astype(np.uint8)

# 3. Separate touching bubbles via distance-map watershed (h = 0.5 px)
bubbles = split_touching(mask, h=0.5)

# 4. Count and measure individual bubbles (8-connectivity)
n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bubbles, connectivity=8)
n_bubbles = n_labels - 1
```

---

## Reproducing the Paper

Follow the notebooks in order to reproduce training, evaluation, and paper figures:

1. **`01_auto_label_colab.ipynb`**: Runs the classical noise-adaptive hysteresis thresholding pipeline ($6\sigma_n$ seed / $3\sigma_n$ growth, per-frame MAD noise estimate) to generate automatic labels and baseline masks.
2. **`02_train_unet_v2_colab.ipynb`**: Trains the ResNet-34 U-Net on the 167-frame dataset (`69` SAM hand-annotated + `98` auto-labelled) using $512 \times 512$ random crops, batch size 8, Adam ($\text{lr} = 4 \times 10^{-4}$), and a combined **3x Weighted BCE + Tversky loss** ($\alpha = 0.3, \beta = 0.7$) with mixed precision (early stopping at 94 epochs, ~45 min on 1x T4 GPU).
3. **`03_inference_and_separation_colab.ipynb`**: Runs inference on unseen frames or full video sequences, applies `split_touching(mask, h=0.5)`, and exports per-bubble CSV tables (`frame, x, y, area_px, equiv_diam_px`).
4. **`04_evaluation_and_paper_stats.ipynb`** & **`src/run_eval.py`**: Computes pixel IoU/precision/recall, 5,000-resample bootstrap 95% CIs, the watershed neck-depth sweep ($h \in \{0.5, 1.0, 2.0, 3.0\}$), and the 30-frame comparison against thresholding.
5. **`05_bubble_size_comparison.ipynb`**: Generates the log-scale equivalent-diameter distributions, Kolmogorov–Smirnov test, and per-bubble size parity plots against the 259 hand-annotated test polygons.

---

## Dataset & Weights

* **Pretrained Weights:** Hosted as an asset under [Releases](https://github.com/<your-username>/cavitation-bubble-segmentation/releases) (kept out of the git tree due to the ~100 MB FP32 checkpoint size).
* **Sample Frames:** Three representative background-subtracted frames (`frame_0247.png`, `frame_0293.png`, `frame_0488.png`) are included in `demo/sample_frames/` for immediate testing.
* **Full Video:** The full ~7,000-frame background-subtracted recording (`Smooth_1_bg subtracted.avi`) is excluded from this repository due to file size; contact the authors or see the data availability statement in the paper for access.

---

## Citation

If you use this code or pretrained weights in your research, please cite:

```bibtex
@article{attrey2026cavitation,
  title   = {Automated Segmentation and Separation of Touching Cavitation Bubbles in High-Speed Imagery},
  author  = {Attrey, Aditya and <Co-authors>},
  journal = {<Journal / Preprint>},
  year    = {2026},
  url     = {https://github.com/<your-username>/cavitation-bubble-segmentation}
}
```

## License

This project is released under the [MIT License](LICENSE).
