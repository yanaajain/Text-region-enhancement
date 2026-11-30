# Text Region Enhancement with U-Net

This project compares a compact U-Net with a classical OpenCV pipeline for locating text in natural images. It uses the [ICDAR 2015 Incidental Scene Text dataset](https://rrc.cvc.uab.es/?ch=4).

## Approach

- **OpenCV baseline:** Adaptive thresholding, Canny edge detection, and morphological closing produce candidate text boxes.
- **U-Net:** Polygon annotations are converted to binary masks. The network learns to segment text pixels using binary cross-entropy and Dice loss. Connected components in the predicted mask are converted to bounding boxes.
- **Evaluation:** Predicted boxes are matched to ground-truth boxes at an intersection-over-union (IoU) threshold of 0.50. Both methods use the same validation split.

## Results

| Method | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| OpenCV baseline | 0.0166 | 0.0426 | 0.0239 |
| U-Net, best epoch (20) | 0.2033 | 0.1835 | 0.1929 |

U-Net improved all three metrics. Its recall of 0.1835 shows that many text regions were still missed. See the [saved metrics](results_compare.json) and [error analysis](error_analysis/).

![Validation F1 across training epochs](f1_convergence.png)

## Run the experiment

From the repository root, install the dependencies and run training on the extracted images and annotations.

```bash
python -m pip install torch numpy opencv-python matplotlib
python realworld.py --icdar-image-dir icdar_extracted_data/icdar_images_zip --icdar-gt-dir icdar_extracted_data/icdar_gt_zip --dropout 0.3 --error-vis-count 4
python convergence.py
```

[`realworld.py`](realworld.py) writes the metrics to `results_compare.json` and saves visual examples of missed and incorrectly detected text regions in `error_analysis/`. [`convergence.py`](convergence.py) plots the saved validation F1 history.
