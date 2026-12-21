
import json
import random

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from app.model import FeatureExtractor
from app.data import (
    NormalImageDataset,
    get_normal_images
)


# Configuration
DATA_DIR = Path(
    "data/mvtec_anomaly_detection/bottle"
)

ARTIFACT_DIR = Path("artifacts/bottle")

MAX_MEMORY_SIZE = 1000
BATCH_SIZE = 4
CALIBRATION_LIMIT = 20
SEED = 42

DEVICE = torch.device("cpu")


def extract_features(model, images):

    with torch.inference_mode():

        features = model(images)

        batch, channels, height, width = features.shape

        patches = features.permute(
            0, 2, 3, 1
        ).reshape(-1, channels)

    return patches


def get_anomaly_score(model, image, memory_bank):

    with torch.inference_mode():

        features = model(image)

        patches = features.permute(
            0, 2, 3, 1
        ).reshape(-1, features.shape[1])

        distances = torch.cdist(
            patches,
            memory_bank
        )

        nearest_distances = distances.min(dim=1).values

        score = torch.quantile(
            nearest_distances,
            0.99
        )

    return score.item()


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Load normal training images
    image_paths = get_normal_images(DATA_DIR)

    random.shuffle(image_paths)

    if len(image_paths) < 10:
        raise RuntimeError(
            "At least 10 normal images are recommended."
        )

    calibration_count = max(
        1, int(len(image_paths) * 0.20)
    )

    calibration_files = image_paths[
        :calibration_count
    ][:CALIBRATION_LIMIT]

    fitting_files = image_paths[
        calibration_count:
    ]

    print("Training images:", len(fitting_files))
    print("Calibration images:", len(calibration_files))

    # 2. Load feature extractor
    model = FeatureExtractor().to(DEVICE)
    model.eval()

    # 3. Build feature memory
    dataset = NormalImageDataset(fitting_files)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_features = []

    print("\nExtracting normal features...")

    for batch_index, images in enumerate(loader):

        images = images.to(DEVICE)

        patches = extract_features(
            model,
            images
        )

        all_features.append(patches)

        print(
            f"Processed batch {batch_index + 1}/{len(loader)}"
        )

    all_features = torch.cat(
        all_features,
        dim=0
    )

    print("Total feature patches:", len(all_features))

    # 4. Randomly sample normal memory patches
    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        len(all_features),
        generator=generator
    )[:MAX_MEMORY_SIZE]

    memory_bank = all_features[indices].contiguous()

    print("Memory bank shape:", memory_bank.shape)

    # 5. Calibrate threshold using held-out normal images
    calibration_dataset = NormalImageDataset(
        calibration_files
    )

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    calibration_scores = []

    print("\nCalibrating anomaly threshold...")

    for index, image in enumerate(calibration_loader):

        image = image.to(DEVICE)

        score = get_anomaly_score(
            model,
            image,
            memory_bank
        )

        calibration_scores.append(score)

        print(
            f"Calibration image {index + 1}: {score:.5f}"
        )

    threshold = float(
        np.quantile(calibration_scores, 0.99)
    )

    # 6. Save artifacts
    torch.save(
        memory_bank,
        ARTIFACT_DIR / "memory_bank.pt"
    )

    metadata = {
        "category": "bottle",
        "threshold": threshold,
        "memory_size": len(memory_bank),
        "feature_dimension": 384,
        "image_size": 224,
        "seed": SEED,
        "calibration_images": len(calibration_scores)
    }

    with open(
        ARTIFACT_DIR / "threshold.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nTraining completed!")
    print("Threshold:", threshold)
    print("Artifacts saved in:", ARTIFACT_DIR)


if __name__ == "__main__":
    main()


