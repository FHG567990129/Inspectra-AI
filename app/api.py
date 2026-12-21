
import base64
import io
import logging
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.inference import AnomalyPredictor



app = FastAPI(
    title="Inspectra AI API",
    description="Industrial bottle defect detection using PyTorch",
    version="1.0.0"
)


predictor = AnomalyPredictor()



@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "Inspectra AI",
        "category": "bottle"
    }



def create_heatmap(anomaly_map):
    buffer = io.BytesIO()

    plt.figure(figsize=(5, 5))
    plt.imshow(anomaly_map, cmap="jet")
    plt.colorbar(label="Anomaly intensity")
    plt.title("Inspectra AI Anomaly Heatmap")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight"
    )

    plt.close()

    buffer.seek(0)

    encoded_image = base64.b64encode(
        buffer.read()
    ).decode("utf-8")

    return encoded_image



@app.post("/predict")
def predict_image(file: UploadFile = File(...)):

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    contents = file.file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    temp_path = None

    try:
       
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_file.write(contents)
            temp_path = Path(temp_file.name)

       
        try:
            with Image.open(temp_path) as image:
                image.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="The file is not a valid image."
            )

        result = predictor.predict(temp_path)

        
        heatmap_image = create_heatmap(
            result["anomaly_map"]
        )

        return {
            "filename": file.filename,
            "prediction": result["prediction"],
            "is_anomaly": result["is_anomaly"],
            "anomaly_score": result["score"],
            "threshold": result["threshold"],
            "heatmap_base64": heatmap_image
        }

    except HTTPException:
        raise

    except Exception:
        logging.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the server logs."
        )

    finally:
       
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

        file.file.close()
