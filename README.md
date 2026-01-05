# Instance-Aware Scientific Image Forgery Detection

This project implements an **instance-aware deep learning pipeline** for detecting and segmenting
copy–move forgeries in scientific images. The system is designed to handle **multiple forged regions**
originating from the same or different source areas, which is common in microscopy and laboratory data.

The solution was developed and evaluated as part of a **Kaggle Scientific Image Forgery Detection competition**.

---

## 🔍 Problem Overview

Scientific images can be manipulated through **copy–move forgery**, where regions are duplicated,
transformed, and pasted within the same image.  
Unlike standard segmentation tasks, a single image may contain **multiple forged instances**, each
corresponding to a different copied source region.

**Goal:**
- Detect whether an image is forged or authentic
- Segment forged regions
- Separate individual forged instances when multiple source copies exist 

---

## 🧠 Approach Summary

The pipeline uses a **dual-head, instance-aware segmentation model**:

- **Binary Segmentation Head**  
  Detects forged vs authentic pixels -- As Binary Mask(1-forged, 0-authentic)

- **Embedding Head**  
  Learns pixel-level embeddings to separate different forged instances

Instance-level supervision is derived from multi-instance ground-truth masks provided as stacked `.npy` files.

---

## 🏗️ Model Architecture

- **Backbone:** EfficientNet-B0 (pretrained)
- **Attention Module:** Channel-wise instance-aware attention
- **Decoder:** Upsampling convolutional decoder with Batch Normalization
- **Heads:**
  - Binary head → forged vs authentic mask
  - Embedding head → low-dimensional pixel embeddings (for instance separation)

---

## 📊 Loss Functions

Training combines multiple objectives:

- **Dice Loss**  
  Optimizes global forged-region segmentation

- **Instance Compactness Loss**  
  Encourages embeddings of the same instance to be close

- **Instance Separation Loss**  
  Encourages embeddings of different instances to be far apart

Final loss is a weighted combination of the above.

---

## 📁 Dataset Handling

- Forged images have corresponding `.npy` mask files of shape `(N, H, W)`
- Each channel represents a distinct forged instance
- Authentic images have no masks
- A custom PyTorch `Dataset` and `collate_fn` handle variable numbers of instances per image

---

## 🔄 Training Pipeline

1. Load images and multi-instance masks
2. Apply spatial and photometric augmentations
3. Train the model using combined segmentation and instance losses
4. Validate using Dice score on combined masks
5. Save best-performing checkpoint

---

## 🔎 Inference & Post-processing

- Binary mask prediction via thresholding
- Morphological operations to clean noise
- Optional K-Means clustering on embeddings to recover individual forged instances
- Conversion of final masks to **RLE format** for Kaggle submission

---
