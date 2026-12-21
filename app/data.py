
from pathlib import Path

from torch.utils.data import Dataset
from app.preprocessing import (
    load_image,
    preprocess_image
)


class NormalImageDataset(Dataset):

    def __init__(self, image_paths):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]

        image = load_image(image_path)

        tensor = preprocess_image(image)

        return tensor


def get_normal_images(data_dir):

    train_dir = (
        Path(data_dir) / "train" / "good"
    )

    extensions = {".png", ".jpg", ".jpeg"}

    image_paths = sorted([
        path for path in train_dir.iterdir()
        if path.suffix.lower() in extensions
    ])

    if not image_paths:
        raise RuntimeError(
            f"No training images found in {train_dir}"
        )

    return image_paths
