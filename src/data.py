"""
UEA BasicMotions dataset: 4 action classes, 6-channel IMU, 100 timesteps.
Download URL: https://timeseriesclassification.com/aeon-toolkit/BasicMotions.zip
"""

import zipfile
from pathlib import Path

import numpy as np
import requests
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

URL = "https://timeseriesclassification.com/aeon-toolkit/BasicMotions.zip"
CLASSES = ["Standing", "Running", "Walking", "Badminton"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def download_basic_motions(data_dir: str | Path = "data") -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "BasicMotions.zip"
    if not zip_path.exists():
        print(f"Downloading BasicMotions from {URL} ...")
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        zip_path.write_bytes(r.content)
        print("Done.")
    return zip_path


def _parse_ts(content: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse a .ts file into (X, y) with X shape (N, T, C)."""
    sequences, labels = [], []
    in_data = False
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@data"):
            in_data = True
            continue
        if line.startswith("@"):
            continue
        if not in_data:
            continue
        parts = line.split(":")
        # last part is the class label
        label_str = parts[-1].strip()
        dim_parts = parts[:-1]
        dims = []
        for dp in dim_parts:
            vals = [float(v) for v in dp.split(",")]
            dims.append(vals)
        sequences.append(np.array(dims, dtype=np.float32).T)  # (T, C)
        labels.append(CLASS_TO_IDX[label_str])
    return np.stack(sequences), np.array(labels, dtype=np.int64)


def load_basic_motions(
    data_dir: str | Path = "data",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_train, y_train, X_test, y_test) with X shape (N, 100, 6)."""
    zip_path = download_basic_motions(data_dir)
    with zipfile.ZipFile(zip_path) as zf:
        train_bytes = zf.read("BasicMotions_TRAIN.ts")
        test_bytes = zf.read("BasicMotions_TEST.ts")
    X_train, y_train = _parse_ts(train_bytes.decode("utf-8"))
    X_test, y_test = _parse_ts(test_bytes.decode("utf-8"))
    return X_train, y_train, X_test, y_test


class TrajectoryDataset(Dataset):
    """Wraps (X, y) numpy arrays; X shape (N, T, C)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)  # (N, T, C) float32
        self.y = torch.from_numpy(y)  # (N,) int64

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:  # type: ignore[override]
        return self.X[index], self.X[index].shape[0], self.y[index]


def collate_fn(
    batch: list[tuple[torch.Tensor, int, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad sequences to max length in batch.

    Returns:
        seqs:    (B, T_max, C) float32
        lengths: (B,) int64
        labels:  (B,) int64
    """
    seqs, lengths, labels = zip(*batch, strict=False)
    lengths = torch.tensor(lengths, dtype=torch.int64)
    padded = pad_sequence(list(seqs), batch_first=True)  # (B, T_max, C)
    labels = torch.stack(labels)
    return padded, lengths, labels
