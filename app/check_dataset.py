
from pathlib import Path

DATA_DIR = Path("data/mvtec_anomaly_detection/bottle")

train_dir = DATA_DIR / "train" / "good"
test_dir = DATA_DIR / "test"
mask_dir = DATA_DIR / "ground_truth"

if not train_dir.exists():
    raise FileNotFoundError(f"Training directory not found: {train_dir}")

extensions = {".png", ".jpg", ".jpeg"}

train_images = [
    p for p in train_dir.iterdir()
    if p.suffix.lower() in extensions
]

print("Training normal images:", len(train_images))

for folder in sorted(test_dir.iterdir()):
    if folder.is_dir():
        images = [
            p for p in folder.iterdir()
            if p.suffix.lower() in extensions
        ]
        print(f"Test/{folder.name}: {len(images)}")

print("Ground truth directory exists:", mask_dir.exists())

if len(train_images) < 10:
    raise RuntimeError("Not enough training images found!")

print("\nDataset verification successful!")

