"""Read paired face crops and spectrograms from the MIMONet split files."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class AudioVisualDataset(Dataset):
    def __init__(self, root, training, dataset="ravdess", fold=3):
        split, prefix = ("training", "train") if training else ("evaluation", "eval")
        if dataset == "cremad":
            fold = 0
        path = Path(root) / "Core" / f"{split}_data_{fold}.csv"
        self.samples = []
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                face = path.parent / row[f"{prefix}_faces"]
                spec = path.parent / row[f"{prefix}_spectrograms"]
                emotion = int(row[f"{prefix}_emotion"]) - (1 if dataset == "ravdess" else 0)
                gender = int(row[f"{prefix}_gender"])
                if not 0 <= emotion < (8 if dataset == "ravdess" else 6) or gender not in (0, 1):
                    raise ValueError(f"Invalid {dataset} labels in {path}")
                self.samples.append((face, spec, emotion, gender))
        if not self.samples:
            raise ValueError(f"No samples in {path}. Check preprocessing and the actor split.")

    def __getitem__(self, index):
        face, spec, emotion, gender = self.samples[index]
        with Image.open(face) as image:
            pixels = np.array(image.convert("RGB").resize((224, 224)))
        image = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
        features = np.load(spec, allow_pickle=False)
        if features.shape != (64, 64, 3):
            raise ValueError(f"Expected a 64 x 64 x 3 spectrogram in {spec}, got {features.shape}")
        audio = torch.from_numpy(features).permute(2, 0, 1).float()
        return image, audio, emotion, gender

    def __len__(self):
        return len(self.samples)
