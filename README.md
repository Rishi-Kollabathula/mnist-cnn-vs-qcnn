# Comparative Analysis of Classical CNN and Hybrid Quantum CNN for MNIST Digit Classification

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DL-red)
![PennyLane](https://img.shields.io/badge/PennyLane-Quantum%20ML-green)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-orange)

A controlled head-to-head comparison between a **custom classical CNN** and a **hybrid quantum-classical CNN (QCNN)** for 10-class classification of handwritten digits on the **full MNIST** dataset. Both models are trained and evaluated under identical conditions: the same data splits, optimizer, scheduler, and 3-fold evaluation to ensure statistical significance.

> **Headline result:** The classical CNN reaches **99.34%** mean accuracy, while the hybrid QCNN achieves a highly competitive **98.64%** using a more compact parameter set (**102k** vs **106k**).

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Problem Definition](#2-problem-definition)
3. [Objectives and Scope](#3-objectives-and-scope)
4. [Dataset Description](#4-dataset-description)
5. [Dataset Preprocessing](#5-dataset-preprocessing)
6. [Classical CNN Model](#6-classical-cnn-model)
7. [Hybrid QCNN Model](#7-hybrid-qcnn-model)
8. [Comparison and Results](#8-comparison-and-results)
9. [Key Takeaways](#9-key-takeaways)
10. [Project Structure](#10-project-structure)
11. [Getting Started](#11-getting-started)
12. [Limitations](#12-limitations)

---

## 1. Problem Statement

Automated recognition of handwritten digits is a cornerstone of computer vision. While classical CNNs have mastered this task, the emergence of Quantum Machine Learning (QML) offers new paradigms for feature extraction. The core scientific question is: **Can hybrid quantum-classical architectures match or exceed classical performance on standard benchmarks like MNIST when architectural complexity is kept comparable?**

---

## 2. Problem Definition

The task is to classify grayscale images of size $28 \times 28$ pixels into one of 10 categories (digits 0-9). We implement two distinct pipelines—one purely classical and one utilizing a "Quanvolutional" layer—to compare their efficiency, accuracy, and learning dynamics.

---

## 3. Objectives and Scope

*   **Parity:** Compare models with similar parameter counts (~100k) to isolate the impact of the quantum layer.
*   **Scale:** Use the full MNIST dataset (70,000 images) instead of subsets.
*   **Robustness:** Incorporate data re-uploading and learnable encoding in the QCNN to maximize its expressivity.
*   **Evaluation:** Use multiple seeds to report mean and standard deviation for all metrics.

---

## 4. Dataset Description

| Property | Value |
|---|---|
| Name | MNIST Handwritten Digit Dataset |
| Source | `torchvision.datasets` |
| Total Samples | 70,000 |
| Training/Validation | 54,000 / 6,000 |
| Testing | 10,000 |
| Input Size | 28 × 28 × 1 (Grayscale) |
| Classes | 10 (Digits 0 through 9) |

---

## 5. Dataset Preprocessing

1.  **Normalization:** Pixel values scaled from [0, 255] to [0, 1].
2.  **Splitting:** A stratified 90/10 split on the training set creates the validation set.
3.  **Reproducibility:** Seeded loaders ensure both CNN and QCNN receive identical batches during training.

---

## 6. Classical CNN Model

The classical baseline uses two convolutional blocks for feature extraction followed by a shared classifier head.

<p align="center">
  <img src="images/cnn_architecture.png" alt="Classical CNN Architecture" width="90%">
</p>

### Pipeline Detail
<p align="center">
  <img src="images/cnn_flowchart.png" alt="CNN Pipeline Diagram" width="90%">
</p>

| Stage | Details | Output Shape |
|---|---|---|
| Input | Grayscale Image | 28×28×1 |
| Block 1 | Conv2D(16, 3×3) → BN → ReLU → Stride 2 | 14×14×16 |
| Block 2 | Conv2D(32, 3×3) → BN → ReLU → MaxPool | 7×7×32 |
| Shared Head | Conv Blocks + Flatten + FC (128→84→10) | 10 |

---

## 7. Hybrid QCNN Model

The QCNN replaces the classical front-end with a hybrid stem and a **Quanvolutional layer** comprising 8 independent 4-qubit quantum filters.

<p align="center">
  <img src="images/qcnn_architecture.png" alt="Hybrid QCNN Pipeline" width="90%">
</p>

### Quantum Layer Architecture
The quantum circuit utilizes **Data Re-uploading** to act as a universal function approximator.

<p align="center">
  <img src="images/quantum_layer_detail.png" alt="Quantum Circuit Details" width="90%">
</p>

| Component | Details |
|---|---|
| **Classical Stem** | Conv2D blocks (1→8→4) to reduce spatial dimensions and extract initial local features. |
| **Patch Extraction** | $2 \times 2$ patches extracted with stride 2. |
| **Quantum Circuit** | 4 Qubits: `AngleEmbedding` (Y-Rotation) → `StronglyEntanglingLayers` (2 layers). |
| **Measurement** | Pauli-Z expectation values on all 4 qubits. |
| **Projection** | Classical $1 \times 1$ convolution to map quantum features to the head's expected 32 channels. |

### QCNN Training Flow
<p align="center">
  <img src="images/qcnn_flowchart.png" alt="QCNN Training Flow" width="90%">
</p>

---

## 8. Comparison and Results

### Summary Table (Mean ± Std)

| Model | Test Accuracy | Macro F1 | Total Parameters | Training Time (avg) |
|---|---|---|---|---|
| **Classical CNN** | **99.34%** ± 0.05 | **99.33%** | 106,538 | ~260s |
| **Hybrid QCNN** | 98.64% ± 0.16 | 98.63% | **102,286** | ~1220s |

### Learning Curves
Both models show fast convergence, though the classical CNN exhibits higher stability in validation accuracy.

**Classical CNN:**
<p align="center">
 <img src="images/cnn_learning_curves.png" alt="CNN Curves" width="80%">
</p>

**Hybrid QCNN:**
<p align="center">
  <img src="images/qcnn_learning_curves.png" alt="QCNN Curves" width="80%">
</p>

### Confusion Matrices
Both models exhibit high precision across all digits, with minimal confusion between similar shapes (e.g., 4 and 9).

**Classical CNN:**
<p align="center">
  <img src="images/cnn_confusion_matrix.png" alt="CNN Confusion Matrix" width="90%">
</p>

**Hybrid QCNN:**
<p align="center">
  <img src="images/qcnn_confusion_matrix.png" alt="QCNN Confusion Matrix" width="90%">
</p>

---

## 9. Key Takeaways

*   **Quantum Competitiveness:** The QCNN achieves **~98.6%** accuracy, demonstrating that quantum circuits can effectively extract complex features for multi-class classification on full-scale datasets.
*   **Parameter Efficiency:** The QCNN matches near-SOTA performance with **4.2k fewer parameters** than the classical baseline.
*   **Simulation Overhead:** QCNN training is significantly slower (~4.7x) due to the overhead of simulating quantum states on classical CPUs.
*   **Inductive Bias:** The classical CNN's edge-detection bias remains superior for the well-defined geometric features of MNIST digits.

---

## 10. Project Structure

```text
mnist-cnn-vs-qcnn/
├── data/                         # MNIST raw data
├── results_full/                 # Generated metrics, plots, and JSONs
├── images/                       # Architecture and result diagrams
├── 01_classical_cnn_full.ipynb   # Baseline training notebook
├── 02_hybrid_qcnn_full.ipynb     # Hybrid model training notebook
├── 03_compare_results.ipynb      # Visualization and statistical analysis
├── run_all.py                    # Master script to run entire pipeline
├── requirements_full.txt         # Dependency list
└── README.md                     # Documentation
```

---

## 11. Getting Started

### 1. Installation
```bash
# Clone the repo
git clone https://github.com/your-username/mnist-cnn-vs-qcnn.git
cd mnist-cnn-vs-qcnn

# Install dependencies
pip install -r requirements_full.txt

# (Optional) For 3x faster quantum simulation
pip install pennylane-lightning
```

### 2. Execution
Run the notebooks in sequence (01 → 02 → 03) or use the master script:
```bash
python run_all.py
```

---

## 12. Limitations

*   **Simulator Usage:** Results are based on noiseless simulation; performance on real QPUs would be subject to decoherence and gate noise.
*   **Compute:** High simulation cost limits the exploration of deeper quantum circuits or larger patch sizes.
*   **Task Simplicity:** MNIST may not be complex enough to reveal the true "Quantum Advantage" found in higher-dimensional data.

---

## Step-by-Step GitHub Push Guide

1.  **Initialize:** `git init`
2.  **Add Images:** Create an `images/` folder and place the provided files (1.png to 9.png) inside.
3.  **Clean results:** Do not push the `data/` or large `results_full/` folders. Use a `.gitignore`.
4.  **Add files:** `git add .`
5.  **Commit:** `git commit -m "Initial commit: MNIST Classical vs Hybrid QCNN"`
6.  **Push:**
    ```bash
    git remote add origin <your-repo-url>
    git branch -M main
    git push -u origin main
    ```

---
*Acknowledgements: Dataset provided by MNIST (LeCun et al.). Quantum simulation powered by PennyLane.*