# Object Detection with YOLO11 on Oxford Pets

This project implements an object-detection pipeline for the
Oxford-IIIT Pet dataset using Ultralytics YOLO11. It includes dataset
acquisition, exploratory analysis, preprocessing and augmentation,
two model configurations, training, evaluation, and report generation.

The notebook was developed for the P170M011 Image Processing and Computer
Vision course.

## Project Files

- `homework.ipynb` - Complete experiment notebook.
- `IPCV HomeWork.docx` - Course assignment description.
- `README.md` - Project setup and usage guide.

## Experiment Summary

The notebook compares COCO-pretrained YOLO11 models fine-tuned on the
Roboflow Oxford Pets object-detection export:

| Configuration | Model | Epochs | Batch | Image size | Mosaic |
|---|---|---:|---:|---:|---:|
| A | YOLO11n | 50 | 16 | 640 | 1.0 |
| B | YOLO11s | 50 | 16 | 640 | 0.5 |

Configuration A measures the compact YOLO11n model with default mosaic
augmentation. Configuration B measures YOLO11s with mosaic augmentation
probability reduced to 0.5.

## Notebook Workflow

1. Install and import required packages.
2. Download the Oxford Pets dataset in YOLO format.
3. Analyze class balance, image counts, and bounding-box statistics.
4. Configure preprocessing and augmentation.
5. Train both YOLO11 configurations.
6. Compare accuracy, inference speed, and model size.
7. Generate plots and a report skeleton.

## Requirements

- Python 3.9 or newer
- NVIDIA GPU and CUDA strongly recommended
- Jupyter Notebook or JupyterLab

The notebook installs its Python dependencies at the beginning.
They include:

- `ultralytics`
- `roboflow`
- `torch` and `torchvision`
- `matplotlib`
- `seaborn`
- `pandas`
- `numpy`
- `opencv-python-headless`
- `pillow`
- `pyyaml`
- `tqdm`

## Setup

Create a virtual environment and install Jupyter:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter
```

Start Jupyter and open the notebook:

```bash
jupyter notebook homework.ipynb
```

Run all cells in order. The first cells install the remaining dependencies
and initialize reproducibility settings.

## Dataset Access

The notebook downloads the dataset using Roboflow. An API key may be
required for the download. Configure it through the notebook or a
Roboflow environment variable; do not commit the key to the repository.

The downloaded dataset is stored under:

```text
datasets/oxford_pets_yolo/
```

## Training

The notebook uses a 50-epoch training schedule, batch size 16, image size
640, SGD by default, and early-stopping patience 15. Seed 42 is used for
reproducible Python, NumPy, and PyTorch behavior.

Ultralytics training results are written below `runs/detect/`, including:

- Trained weights
- Training and validation plots
- Confusion matrices
- Precision-recall curves
- Per-class metrics

For a faster first run, reduce the number of epochs or start with
`yolo11n.pt`.

## Evaluation

The notebook compares:

- Mean average precision
- Precision and recall
- Training time
- Model parameter count
- Model file size
- Frames per second

It also saves visualizations for class distribution, bounding-box
dimensions, training curves, and predictions.

## Notes

- YOLO11's official checkpoints use Ultralytics' CSP-based backbone.
- A ResNet50-based YOLO variant would require a custom backbone
  configuration and custom pretrained weights, so this experiment uses
  official COCO-pretrained YOLO11 checkpoints.
- Because of this setup, YOLO11n and YOLO11s are fine-tuned rather than
  trained from randomly initialized weights.
