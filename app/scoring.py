import torch
import torch.nn.functional as F


def score_features(features, memory_bank):
    """Return (image score, anomaly map) for the features of one image.

    Training and inference both use this function, so the threshold is
    calibrated on the same kind of score that predictions are made with.
    """
    batch, channels, height, width = features.shape

    patches = features.permute(0, 2, 3, 1).reshape(-1, channels)

    nearest = torch.cdist(patches, memory_bank).min(dim=1).values

    anomaly_map = F.interpolate(
        nearest.reshape(batch, 1, height, width),
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    score = torch.quantile(anomaly_map.flatten(1), 0.99, dim=1).item()

    return score, anomaly_map
