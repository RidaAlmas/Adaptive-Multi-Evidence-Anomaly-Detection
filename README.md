
# Adaptive Multi-Evidence Framework for Open-Vocabulary Industrial Anomaly Detection

## Overview

This project presents an adaptive multi-evidence framework for detecting and localizing industrial anomalies, including defects that may not be explicitly known during threshold calibration.

The framework combines open-vocabulary region localization, pretrained visual feature extraction, normal-reference similarity search, probabilistic normality estimation, and evidence fusion.

## Objectives

- Detect normal and anomalous industrial products.
- Localize suspicious regions in product images.
- Identify potentially unseen defect categories.
- Combine multiple anomaly evidence sources.
- Support selective updates to the normal reference memory.

## Proposed Pipeline

Input Image
→ Grounding DINO
→ Suspicious Region Localization
→ ROI Extraction
→ DINOv2 Feature Extraction
→ FAISS Memory Bank + Normalizing Flow
→ Multi-Evidence Score Fusion
→ Adaptive Threshold
→ NORMAL / ANOMALY

## Technologies Used

- Python
- PyTorch
- Grounding DINO
- DINOv2
- FAISS
- RealNVP Normalizing Flow
- PCA
- OpenCV
- FastAPI
- Swagger UI
- Google Colab
- CUDA GPU

## Dataset

MVTec AD - Bottle Category

- Training: 209 normal images
- Testing: 83 images
- Test categories: Good, Broken Large, Broken Small, Contamination

The dataset is not included in this repository. Please obtain it from the official MVTec AD source and follow its license terms.

## Experimental Results

| Metric | Result |
|---|---:|
| Classification Accuracy | 93.98% |
| Precision | 96.77% |
| Recall | 95.24% |
| F1-score | 96.00% |
| Global Fusion ROC-AUC | 98.89% |
| Mean Pixel AUROC | 98.93% |
| Mean Pixel AP | 81.12% |

These are experimental results obtained using the bottle-category evaluation setup.

## Backend

The project includes a FastAPI backend for image prediction and API testing.

Run the backend:

```bash
python -m uvicorn backend.main:app --reload
```

Swagger documentation:

http://127.0.0.1:8000/docs

## Project Structure

- backend/: API implementation
- src/: feature extraction and anomaly verification
- scripts/: training, memory bank building and testing
- notebooks/: Google Colab experiments
- results/: evaluation plots and result files
- docs/: project documentation

## Future Work

- Evaluate on more industrial categories.
- Improve small-defect localization.
- Perform additional benchmark evaluation.
- Improve calibration and memory update strategies.

## Authors

Major Project Team  
VNR Vignana Jyothi Institute of Engineering and Technology  
Hyderabad, India
