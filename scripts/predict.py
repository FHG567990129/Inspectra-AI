
import argparse

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from app.inference import AnomalyPredictor
from app.preprocessing import load_image

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Path to input image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    predictor = AnomalyPredictor()

    image = load_image(image_path)

    result = predictor.predict(image_path)

    print("\nVISIONGUARD AI PREDICTION")
    print("------------------------")

    print("Prediction:", result["prediction"])
    print("Anomaly score:", result["score"])
    print("Threshold:", result["threshold"])
    print("Is anomaly:", result["is_anomaly"])

    # Normalize heatmap for visualization only
    anomaly_map = result["anomaly_map"]

    anomaly_map = (
        anomaly_map - anomaly_map.min()
    ) / (
        anomaly_map.max() - anomaly_map.min() + 1e-8
    )

    image = image.resize((224, 224))

    # Save heatmap visualization
    Path("results").mkdir(exist_ok=True)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(image)
    plt.imshow(
        anomaly_map,
        cmap="jet",
        alpha=0.5
    )

    plt.title("Anomaly Heatmap")
    plt.axis("off")

    output_path = (
        Path("results") /
        f"{image_path.stem}_heatmap.png"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print("\nHeatmap saved:", output_path)

if __name__ == "__main__":
    main()