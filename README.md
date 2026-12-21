# Inspectra AI
### Intelligent Industrial Vision & Anomaly Detection

**Inspectra AI** is an AI-powered industrial visual inspection system designed to identify defects and anomalies in product images using deep learning and computer vision.

Built with **PyTorch, FastAPI, Streamlit, and Docker**, the project demonstrates an end-to-end machine learning application, from feature extraction and anomaly detection to API deployment and interactive visualization.

---

## Project Overview

Traditional industrial quality inspection often requires manual examination, which can be time-consuming and inconsistent.

Inspectra AI aims to automate visual inspection by learning patterns from normal product images and identifying deviations that may indicate defects.

The current implementation focuses on the **Bottle category** of the MVTec Anomaly Detection (MVTec AD) dataset.

### Key Features

- Deep-learning-based visual anomaly detection.
- ResNet18 feature extraction using pretrained weights.
- Memory-bank-based nearest-neighbor anomaly scoring.
- Image-level anomaly classification.
- Approximate anomaly localization through heatmaps.
- FastAPI REST API for model inference.
- Streamlit dashboard for interactive image inspection.
- Docker support for backend deployment.

---

## System Architecture

```text
              User
               |
               v
       Streamlit Frontend
               |
          HTTP Request
               |
               v
         FastAPI Backend
               |
               v
       PyTorch Model
               |
       ResNet18 Feature
          Extraction
               |
               v
         Memory Bank
               |
       Nearest Neighbor
          Comparison
               |
               v
       Anomaly Score
               |
          Threshold
               |
               v
       Prediction Result
               |
        Anomaly Heatmap
               |
               v
       Streamlit Dashboard
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision |
| Feature Extractor | ResNet18 |
| Backend | FastAPI |
| Frontend | Streamlit |
| API Communication | Requests |
| Model Deployment | Docker |
| Dataset | MVTec AD |

---

## Model Architecture

Inspectra AI uses a lightweight, PatchCore-inspired anomaly detection approach.

### 1. Feature Extraction

A pretrained ResNet18 model extracts visual features from input images.

Features from intermediate ResNet18 layers are combined to capture both local details and higher-level visual patterns.

### 2. Memory Bank

Feature representations extracted from normal training images are stored in a memory bank.

This memory bank represents the learned characteristics of normal products.

### 3. Anomaly Detection

During inference:

- Extract features from the input image.
- Compare input features against the normal-feature memory bank.
- Calculate nearest-neighbor distances.
- Generate an anomaly score and approximate anomaly map.

### 4. Classification

The anomaly score is compared against a threshold calibrated using normal calibration images.

The system produces one of two predictions:

- **NORMAL:** No anomaly detected above the threshold.
- **DEFECTIVE:** Anomaly score exceeds the threshold.

> Note: This is a PatchCore-inspired implementation, not an exact reproduction of the original PatchCore algorithm. The anomaly score is not a probability, and the heatmap is an approximate localization visualization.

---

## Project Structure

```text
Inspectra-AI/
│
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── model.py
│   ├── data.py
│   ├── scoring.py
│   ├── inference.py
│   └── preprocessing.py
│
├── frontend/
│   └── streamlit_app.py
│
├── artifacts/
│   └── bottle/
│       ├── memory_bank.pt
│       └── threshold.json
│
├── scripts/
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
│
├── data/
│   └── mvtec_anomaly_detection/
│
├── results/
│
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

*Generated model artifacts may be excluded from Git. Generate them locally using the training instructions if they are not included in the repository.*

---

## Dataset

This project uses the **MVTec Anomaly Detection (MVTec AD)** dataset.

- Dataset: MVTec AD
- Current category: Bottle
- Training: Normal product images
- Testing: Normal and defective product images

Dataset source:

[Download MVTec AD from Kaggle](https://www.kaggle.com/datasets/ipythonx/mvtec-ad?resource=download)

Please review the dataset licence and attribution requirements before redistributing the data or using the project commercially.

---

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- VS Code (recommended)
- Docker Desktop (for containerized backend deployment)

### 1. Clone the repository

```bash
git clone https://github.com/FHG567990129/Inspectra-AI.git
```

```bash
cd Inspectra-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the MVTec AD dataset and place the Bottle category in the expected dataset directory.

The training script expects normal training images under:

```text
data/mvtec_anomaly_detection/bottle/train/good/
```

The evaluation script also requires the test images, with defect-free images in `test/good/`.

### 5. Train the model

```bash
python -m scripts.train
```

This generates the memory bank and calibrated threshold in:

```text
artifacts/bottle/
```

`memory_bank.pt` is not stored in Git, so you must train once before starting the API or building the Docker image. Train again whenever the scoring code changes.

To check a single image:

```bash
python -m scripts.predict --image path/to/image.png
```

---

## Running the Application

Inspectra AI uses two separate services: FastAPI for inference and Streamlit for the user interface.

### 1. Start FastAPI

Open the first terminal:

```bash
python -m uvicorn app.api:app --reload
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 2. Start Streamlit

Open a second terminal and activate the same virtual environment.

Run:

```bash
python -m streamlit run frontend/streamlit_app.py
```

Frontend:

`http://localhost:8501`

### 3. Perform inference

1. Open the Streamlit dashboard.
2. Upload a JPG, JPEG, or PNG product image.
3. Click **Analyze Image**.
4. View the prediction and anomaly score.
5. Inspect the generated anomaly heatmap.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check backend availability |
| POST | `/predict` | Upload an image and receive an anomaly prediction |

Interactive API documentation:

`http://127.0.0.1:8000/docs`

---

## Docker Deployment

The current Dockerfile packages the FastAPI backend and its model artifacts.

### Build the Docker image

```bash
docker build -t inspectra-ai:latest .
```

### Run the container

```bash
docker run -d --name inspectra-container -p 8000:8000 inspectra-ai:latest
```

Access the API:

`http://127.0.0.1:8000/docs`

The Streamlit frontend currently runs separately using the local Streamlit command described above.

---

## Model Evaluation

The project includes an evaluation script for measuring image-level anomaly detection performance.

Run:

```bash
python -m scripts.evaluate
```

The evaluation includes:

- AUROC
- Precision
- Recall
- F1-score
- Confusion matrix

Actual evaluation results should be added here after running the evaluation script. No performance values are assumed or fabricated.

---

## Limitations

- The current implementation focuses on the Bottle category.
- The model uses a lightweight PatchCore-inspired approach.
- Heatmaps provide approximate anomaly localization rather than precise defect segmentation.
- Anomaly scores are distance-based scores, not calibrated probabilities.
- CPU inference may take longer than GPU inference.
- Pretrained ResNet18 weights may need to be downloaded if they are not cached.
- Performance on other product categories requires additional training and evaluation.

---

## Future Improvements

- Extend support to additional MVTec AD categories.
- Improve anomaly localization and segmentation.
- Add model performance visualizations.
- Improve inference speed and memory efficiency.
- Add automated testing and CI/CD integration.
- Deploy the complete frontend and backend using Docker Compose.
- Explore more advanced anomaly detection architectures.

---

## Learning Outcomes

This project demonstrates practical experience with:

- Deep learning and computer vision.
- Transfer learning using pretrained CNNs.
- Feature extraction and nearest-neighbor search.
- Unsupervised anomaly detection.
- Model evaluation and threshold calibration.
- Building REST APIs using FastAPI.
- Developing interactive ML dashboards using Streamlit.
- Containerizing machine learning applications using Docker.

---

## Author

**Sujoy Ghosh**

AI / Machine Learning Engineering Portfolio Project

GitHub: [FHG567990129](https://github.com/FHG567990129)

---

## Acknowledgements

- [MVTec Anomaly Detection Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- [PyTorch](https://pytorch.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)

---

**Inspectra AI — Bringing Intelligence to Industrial Quality Inspection.**

<img width="1107" height="921" alt="image" src="https://github.com/user-attachments/assets/2f6c0b0a-1820-447b-ad5e-a58aa4079ffa" />
<img width="920" height="930" alt="image" src="https://github.com/user-attachments/assets/5e3bac21-c8cc-484f-b052-0caa756df13d" />




