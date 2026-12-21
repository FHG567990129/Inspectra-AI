
import json

from pathlib import Path

import torch
import torch.nn.functional as F

from app.model import FeatureExtractor
from app.preprocessing import preprocess_image, load_image


class AnomalyPredictor:

    def __init__(self, artifact_dir="artifacts/bottle"):

        self.device = torch.device("cpu")

        artifact_dir = Path(artifact_dir)

        self.model = FeatureExtractor().to(self.device)
        self.model.eval()

        self.memory_bank = torch.load(
            artifact_dir / "memory_bank.pt",
            map_location=self.device,
            weights_only=True
        )

        with open(
            artifact_dir / "threshold.json"
        ) as file:

            metadata = json.load(file)

        self.threshold = metadata["threshold"]

    @torch.inference_mode()
    def predict(self, image_path):

        image = load_image(image_path)

        original_size = image.size

        tensor = preprocess_image(
            image
        ).unsqueeze(0).to(self.device)

        features = self.model(tensor)

        batch, channels, height, width = features.shape

        patches = features.permute(
            0, 2, 3, 1
        ).reshape(-1, channels)

        distances = torch.cdist(
            patches,
            self.memory_bank
        )

        nearest_distances = distances.min(
            dim=1
        ).values

        anomaly_map = nearest_distances.reshape(
            batch, 1, height, width
        )

        anomaly_map = F.interpolate(
            anomaly_map,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        score = torch.quantile(
            anomaly_map.flatten(1),
            0.99,
            dim=1
        ).item()

        is_anomaly = score > self.threshold

        prediction = (
            "DEFECTIVE" if is_anomaly else "NORMAL"
        )

        return {
            "prediction": prediction,
            "score": float(score),
            "threshold": float(self.threshold),
            "is_anomaly": bool(is_anomaly),
            "anomaly_map": anomaly_map.squeeze().cpu().numpy(),
            "original_size": original_size
        }
    