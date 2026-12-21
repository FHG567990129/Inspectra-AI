
import argparse
import json

from pathlib import Path

import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from app.inference import AnomalyPredictor

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum images per test category (0 = all)"
    )

    args = parser.parse_args()

    test_dir = Path(
        "data/mvtec_anomaly_detection/bottle/test"
    )

    predictor = AnomalyPredictor()

    scores = []
    labels = []

    for category_dir in sorted(test_dir.iterdir()):

        if not category_dir.is_dir():
            continue

        label = 0 if category_dir.name == "good" else 1

        images = sorted([
            p for p in category_dir.iterdir()
            if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
        ])

        if args.limit > 0:
            images = images[:args.limit]

        print(f"\nEvaluating: {category_dir.name}")

        for image_path in images:

            result = predictor.predict(image_path)

            scores.append(result["score"])
            labels.append(label)

    scores = np.array(scores)
    labels = np.array(labels)

    predictions = (
        scores > predictor.threshold
    ).astype(int)

    if len(np.unique(labels)) < 2:
        raise RuntimeError(
            "Evaluation requires both normal and defective images."
        )

    auc = roc_auc_score(labels, scores)

    report = classification_report(
        labels,
        predictions,
        target_names=["NORMAL", "DEFECTIVE"],
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        labels,
        predictions
    )

    results = {
        "image_auroc": float(auc),
        "threshold": float(predictor.threshold),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "number_of_images": len(labels)
    }

    Path("results").mkdir(exist_ok=True)

    with open("results/evaluation.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nEVALUATION RESULTS")
    print("------------------")

    print("Image AUROC:", round(auc, 4))
    print("Threshold:", predictor.threshold)

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            labels,
            predictions,
            target_names=["NORMAL", "DEFECTIVE"],
            zero_division=0
        )
    )

    print("\nSaved: results/evaluation.json")

if __name__ == "__main__":
    main()