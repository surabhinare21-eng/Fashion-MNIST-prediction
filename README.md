# PCA-Based Handwritten Digit Classification using SVM

## Overview
This project demonstrates the use of Principal Component Analysis (PCA) for dimensionality reduction on the Scikit-learn Digits dataset and classification using Support Vector Machine (SVM).

The project explores how PCA reduces the number of image features while preserving most of the important information required for accurate digit classification.

---

## Dataset
The project uses the built-in Digits dataset from Scikit-learn.

### Dataset Details
- Total Samples: 1797
- Image Size: 8 × 8
- Total Features: 64
- Classes: Digits 0–9

Dataset loaded using:
```python
from sklearn.datasets import load_digits
```

---

## Technologies Used
- Python
- NumPy
- Matplotlib
- Scikit-learn

---

## Project Workflow

### 1. Load Dataset
The digits dataset is loaded and separated into:
- Feature matrix
- Target labels

---

### 2. Data Normalization
Pixel values are normalized from:
0–16 → 0–1

This improves:
- Numerical stability
- PCA performance
- Model efficiency

---

### 3. Train-Test Split
The dataset is divided into:
- Training data
- Testing data

using an 80–20 split.

---

### 4. Apply PCA
PCA is applied to:
- Identify principal components
- Reduce dimensionality
- Preserve maximum variance

The cumulative explained variance graph helps determine the optimal number of components.

The project preserves 95% variance using:
```python
PCA(n_components=0.95)
```

---

### 5. Dimensionality Reduction

Example:

Before PCA:
```python
(1437, 64)
```

After PCA:
```python
(1437, 29)
```

Benefits:
- Reduced memory usage
- Faster computation
- Efficient model training

---

### 6. Image Reconstruction
Reduced PCA features are reconstructed back into image form using:
```python
pca.inverse_transform()
```

The project compares:
- Original images
- Reconstructed images

Observation:
- Reconstructed digits remain recognizable
- Some fine details are lost

---

### 7. SVM Classification
Support Vector Machine (SVM) classifiers are trained on:
- Original image features
- PCA-reduced features

Accuracy is measured and compared.

---

## Results

### Observations
- PCA effectively compresses image data
- Most important information is retained
- SVM maintains high accuracy after dimensionality reduction
- Training becomes computationally efficient

---

## Advantages of PCA
- Reduces dimensionality
- Removes redundant features
- Improves training speed
- Reduces memory consumption
- Helps visualize high-dimensional data

---

## Limitations of PCA
- Some information loss is unavoidable
- Reduced feature interpretability
- Not ideal for nonlinear datasets

---

## Conclusion
This project demonstrates how PCA can optimize machine learning workflows by reducing dimensionality while maintaining strong classification performance.

Combining PCA with SVM provides:
- Efficient computation
- Reduced storage requirements
- Strong predictive accuracy

The project offers practical understanding of:
- Dimensionality reduction
- Variance preservation
- Image compression
- Feature extraction
- Machine learning optimization

---

## Future Improvements
Possible extensions:
- Compare PCA with t-SNE or LDA
- Use deep learning models
- Evaluate different classifiers
- Hyperparameter tuning for SVM
- Real-time handwritten digit recognition

---

## How to Run

### Install Dependencies
```bash
pip install numpy matplotlib scikit-learn
```

### Run the Project
```bash
python filename.py
```

---

## Output
The project generates:
- Explained variance graph
- Original vs reconstructed images
- Accuracy comparison before and after PCA
- Reduced feature dimensions
