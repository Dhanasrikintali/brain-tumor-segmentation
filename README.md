# 🧠 Brain Tumor Segmentation & Classification

This project implements a deep learning pipeline to detect and classify brain tumors from MRI scans.

## 🚀 Features
- MRI preprocessing (3D → 2D slices)
- U-Net segmentation model
- Dice Score evaluation (0.72)
- CNN classification model (95.88% accuracy)

## 🧠 Pipeline
MRI → Segmentation → Tumor Region → Classification

## 📊 Results
- Dice Score: 0.72
- Classification Accuracy: 95.88%

## 🛠 Tech Stack
- Python
- PyTorch
- OpenCV
- NumPy

## 📂 Dataset
BraTS 2020 dataset (not included due to size)

## ▶ How to Run
```bash
python scripts/train_unet.py
python scripts/train_classifier.py