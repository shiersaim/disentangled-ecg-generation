"""Memory-mapped PTB-XL cache loader for WaveGAN*."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CLASS_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
OFFICIAL_EIGHT_LEADS = (0, 2, 3, 4, 5, 6, 7, 11)
OFFICIAL_EIGHT_LEAD_NAMES = ("I", "III", "aVL", "aVR", "aVF", "V1", "V2", "V6")


class PTBXLCachedDataset(Dataset):
    def __init__(self, cache_dir: str | Path, split: str = "train") -> None:
        self.cache_dir = Path(cache_dir)
        self.split = split
        data_path = self.cache_dir / f"ptbxl_{split}_data.npy"
        label_path = self.cache_dir / f"ptbxl_{split}_labels.npy"
        if not data_path.exists() or not label_path.exists():
            raise FileNotFoundError(
                f"Missing {split} caches in {self.cache_dir}: "
                f"{data_path.name}, {label_path.name}"
            )
        self.data = np.load(data_path, mmap_mode="r")
        self.labels = np.load(label_path, mmap_mode="r")
        if self.data.ndim != 3 or self.data.shape[1:] != (12, 1000):
            raise ValueError(f"Expected data [N,12,1000], got {self.data.shape}")
        if self.labels.shape != (self.data.shape[0], len(CLASS_NAMES)):
            raise ValueError(
                f"Expected labels [{self.data.shape[0]},5], got {self.labels.shape}"
            )

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = np.array(
            self.data[index, OFFICIAL_EIGHT_LEADS, :], dtype=np.float32, copy=True
        )
        label = np.array(self.labels[index], dtype=np.float32, copy=True)
        return torch.from_numpy(signal), torch.from_numpy(label)
