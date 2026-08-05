# Task 23 – Convolutional Neural Networks (CNNs): Convolution, Pooling & Architecture Design

**PKCERT AI & Software Development Internship**
**Intern:** Mahin (Reg. No. 230201012, Batch CS 04B)

## Overview

This task develops a from-first-principles understanding of CNNs. All core computations —
2D convolution, pooling, batch normalization, dropout, and forward/backward propagation
through a full convolutional network — are implemented **from scratch using only NumPy**.
PyTorch is used **only** for the comparative baseline required in Part C, per the task's rules.

**Dataset:** Fashion-MNIST (28×28 grayscale clothing images, 10 classes), downloaded directly
from the official `zalandoresearch/fashion-mnist` GitHub repository (gzip IDX files), since
this dataset has not been used in any prior internship task. A class-balanced stratified subset
(2,000 train / 300 validation / 300 test images) is used to keep training time reasonable for a
pure-NumPy, CPU-only implementation.

## Contents

- `Task23_CNN_Fundamentals.ipynb` — the executed notebook (all outputs, plots, and prints included)
- `task23_cnn_params.pkl` — pickled trained model parameters (weights, biases, BatchNorm stats)
- `README.md` — this file

## Structure

- **Part A – Convolution Fundamentals (20):** naive nested-loop and im2col (matrix-multiplication)
  2D convolution implementations, verified identical (~50x speedup); output-shape formula;
  valid/same/full padding; three fixed kernels (edge, Gaussian blur, sharpen) applied and explained.
- **Part B – Pooling & Regularization (15):** max/average pooling forward + backward (gradient-checked
  against numerical gradients); pooling vs. strided-convolution discussion; BatchNorm and Dropout
  forward/backward from scratch.
- **Part C – Architecture Design & Backpropagation Mini-Project (45):** a 2-conv-layer CNN
  (Conv-BN-ReLU-Pool ×2 → Dense-ReLU-Dropout → Dense) with full manual forward/backward derivations,
  trained with mini-batch SGD+momentum; evaluation (accuracy/precision/recall/F1/confusion matrix);
  PyTorch baseline comparison; a two-variant ablation study (kernel size, presence of pooling); learned
  filter and feature-map visualization.
- **Part D – Analysis & Documentation (20):** model persistence via pickle, pipeline summary, effective
  receptive field calculation, ablation findings, challenges and resolutions, and a reflection on the
  limitations of a manual NumPy implementation vs. a production framework.

## Key results (this run)

| Metric | NumPy (from scratch) | PyTorch (baseline) |
|---|---|---|
| Test Accuracy | 0.827 | 0.807 |
| Test Precision (macro) | 0.825 | 0.832 |
| Test Recall (macro) | 0.827 | 0.807 |
| Test F1 (macro) | 0.822 | 0.808 |

Ablation (test accuracy): baseline (k=3, pooled) **0.827** vs. k=5 pooled **0.770** vs. k=3 no-pooling
**0.773**. Effective receptive fields: baseline 10×10, k=5 16×16, no-pooling 5×5.

Exact numbers vary slightly run-to-run due to stochastic mini-batch training and random weight
initialization; re-running the notebook will reproduce results within a similar range.

## Reproducing

The notebook downloads Fashion-MNIST automatically on first run (via `curl`/GitHub raw URLs baked
into the notebook's data-loading cell — if running elsewhere, download
`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, and
`t10k-labels-idx1-ubyte.gz` from `zalandoresearch/fashion-mnist`'s `data/fashion/` folder into the
notebook's working directory first). Requires `numpy`, `matplotlib`, `scikit-learn`, `pandas`,
`torch`, and `torchvision`.
