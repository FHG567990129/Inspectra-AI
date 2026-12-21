
import json

from pathlib import Path

import torch

from app.model import FeatureExtractor
from app.scoring import score_features
from app.preprocessing import preprocess_image, load_image


class AnomalyPredictor:

    def __init__(self, artifact_dir="artifacts/bottle"):

        self.device = torch.device("cpu")

        artifact_dir = Path(artifact_dir)

        if not (artifact_dir / "memory_bank.pt").exists():
            raise FileNotFoundError(
                f"{artifact_dir / 'memory_bank.pt'} not found. "
                "Train the model first: python -m scripts.train"
            )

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

        score, anomaly_map = score_features(
            features,
            self.memory_bank
        )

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