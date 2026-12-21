# VisionGuard AI – Industrial Defect Detection

An industrial anomaly detection project built using PyTorch and a pretrained ResNet18 feature extractor.

## 1. Project Overview

VisionGuard AI identifies unusual visual patterns in industrial bottle images.

The system learns normal visual patterns from defect-free images and detects anomalies by comparing new image features against a memory bank of normal features.

## 2. Technology Stack

- Python 3.12
- PyTorch
- Torchvision
- ResNet18
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- FastAPI (planned integration)
- Docker (planned deployment)

## 3. Model Architecture

This project implements a lightweight, PatchCore-inspired anomaly detection approach.

Main components:

1. A pretrained ResNet18 extracts visual features.
2. Features from intermediate ResNet layers are combined.
3. A memory bank stores representative normal feature patches.
4. Nearest-neighbor distances measure visual differences.
5. A calibrated threshold is used to classify images as normal or defective.

The ResNet18 feature extractor is frozen; its weights are not updated during this process.

## 4. Dataset

Dataset: MVTec Anomaly Detection (MVTec AD)

Category: Bottle

The project uses normal training images and normal/defective test images.

Download the dataset separately from the official MVTec website or an authorized dataset source.

The dataset is not included in this repository. Please follow its licence terms.

## 5. Project Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd VisionGuard-AI
```

Create a virtual environment:

```bash
py -3.12 -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install PyTorch for CPU:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Install other dependencies:

```bash
python -m pip install -r requirements.txt
```

## 6. Dataset Organization

Place the bottle category in:

```text
data/mvtec_anomaly_detection/bottle/
```

Expected structure:

```text
bottle/
├── train/
│   └── good/
├── test/
│   ├── good/
│   ├── broken_large/
│   ├── broken_small/
│   └── contamination/
└── ground_truth/
```

Verify the dataset:

```bash
python -m app.check_dataset
```

## 7. Train the Anomaly Detection Pipeline

```bash
python -m scripts.train
```

This extracts normal features, creates a memory bank and calculates an anomaly threshold.

The generated artifacts are saved under:

```text
artifacts/bottle/
```

## 8. Predict an Image

```bash
python -m scripts.predict --image "path/to/image.png"
```

The prediction includes:

- Normal or defective classification
- Anomaly score
- Detection threshold
- Anomaly heatmap

The anomaly score is not a probability.

## 9. Evaluate Model Performance

Run:

```bash
python -m scripts.evaluate
```

For a smaller evaluation:

```bash
python -m scripts.evaluate --limit 5
```

The evaluation reports image-level AUROC, confusion matrix, precision, recall and F1-score.

## 10. Project Limitations

- Currently focused on the MVTec AD bottle category.
- Uses a frozen pretrained ResNet18.
- Uses a lightweight PatchCore-inspired memory-bank approach, not the original PatchCore implementation.
- Heatmaps provide approximate anomaly localization.
- Current evaluation focuses on image-level metrics.

## 11. Future Improvements

- Add more MVTec AD categories.
- Integrate a FastAPI prediction service.
- Add Docker deployment.
- Implement pixel-level anomaly evaluation.
- Improve inference speed and model efficiency.

## 12. Project Status

- [x] Dataset preparation
- [x] Feature extraction
- [x] Memory bank creation
- [x] Anomaly threshold calibration
- [x] Image prediction
- [x] Model evaluation
- [x] FastAPI integration
- [x] Docker deployment


## 13. FastAPI Integration

VisionGuard AI provides a REST API built using FastAPI.

### Start the API server

```bash
python -m uvicorn app.api:app --reload
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/predict` | Upload an image and receive a prediction |

### API Documentation

Open the interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

The prediction response contains the classification, anomaly score, detection threshold and Base64-encoded anomaly heatmap.



## 14. Docker Deployment

VisionGuard AI can be packaged and executed using Docker.

### Build Docker Image

```bash
docker build -t visionguard-ai:latest .
```

### Run Docker Container

```bash
docker run -d --name visionguard-container -p 8000:8000 visionguard-ai:latest
```

### Access API Documentation

Open:

http://127.0.0.1:8000/docs

### Check Container Logs

```bash
docker logs visionguard-container
```

### Stop Container

```bash
docker stop visionguard-container
```

### Remove Container

```bash
docker rm visionguard-container
```

## Author

Developed as an AI/ML engineering portfolio project.

<img width="1102" height="930" alt="image" src="https://github.com/user-attachments/assets/bfb7daaa-9381-44c7-a74d-151ad9eac0fb" />
<img width="1082" height="942" alt="image" src="https://github.com/user-attachments/assets/8a616151-63b5-48df-9003-5ec0230b1899" />



