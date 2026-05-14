"""
Classifier training on frozen Mamba encoder embeddings.

Two modes:
  svm    — sklearn SVC(kernel='rbf') on extracted embeddings
  linear — nn.Linear fine-tuned on top of frozen encoder
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

from .data import CLASSES, TrajectoryDataset, collate_fn, load_basic_motions
from .model import SequenceEncoder


def _load_encoder(ckpt_dir: str, input_dim: int, d_model: int, n_layers: int, d_state: int, device) -> SequenceEncoder:
    enc_path = Path(ckpt_dir) / "encoder.pt"
    if not enc_path.exists():
        raise FileNotFoundError(f"Encoder checkpoint not found: {enc_path}. Run train_ae first.")
    encoder = SequenceEncoder(input_dim=input_dim, d_model=d_model, n_layers=n_layers, d_state=d_state).to(device)
    encoder.load_state_dict(torch.load(enc_path, map_location=device))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


@torch.no_grad()
def _extract_embeddings(encoder: SequenceEncoder, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    zs, ys = [], []
    for seqs, lengths, labels in loader:
        seqs, lengths = seqs.to(device), lengths.to(device)
        z = encoder(seqs, lengths)
        zs.append(z.cpu().numpy())
        ys.append(labels.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def train_svm(
    d_model: int = 32,
    n_layers: int = 2,
    d_state: int = 16,
    data_dir: str = "data",
    ckpt_dir: str = "checkpoints",
    device: str | None = None,
) -> float:
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))

    X_train, y_train, X_test, y_test = load_basic_motions(data_dir)
    input_dim = X_train.shape[-1]

    encoder = _load_encoder(ckpt_dir, input_dim, d_model, n_layers, d_state, dev)

    train_loader = DataLoader(TrajectoryDataset(X_train, y_train), batch_size=40, collate_fn=collate_fn)
    test_loader = DataLoader(TrajectoryDataset(X_test, y_test), batch_size=40, collate_fn=collate_fn)

    Z_train, y_tr = _extract_embeddings(encoder, train_loader, dev)
    Z_test, y_te = _extract_embeddings(encoder, test_loader, dev)

    scaler = StandardScaler()
    Z_train = scaler.fit_transform(Z_train)
    Z_test = scaler.transform(Z_test)

    clf = SVC(kernel="rbf", C=10.0, gamma="scale")
    clf.fit(Z_train, y_tr)
    acc = accuracy_score(y_te, clf.predict(Z_test))
    print(f"[SVM] Test accuracy: {acc:.4f} ({int(acc*len(y_te))}/{len(y_te)})")
    return acc


def train_linear(
    epochs: int = 100,
    lr: float = 1e-3,
    d_model: int = 32,
    n_layers: int = 2,
    d_state: int = 16,
    data_dir: str = "data",
    ckpt_dir: str = "checkpoints",
    device: str | None = None,
) -> float:
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))

    X_train, y_train, X_test, y_test = load_basic_motions(data_dir)
    input_dim = X_train.shape[-1]
    n_classes = len(CLASSES)

    encoder = _load_encoder(ckpt_dir, input_dim, d_model, n_layers, d_state, dev)

    clf_head = nn.Linear(d_model, n_classes).to(dev)
    opt = torch.optim.Adam(clf_head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TrajectoryDataset(X_train, y_train),
        batch_size=16, shuffle=True, collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        TrajectoryDataset(X_test, y_test),
        batch_size=40, collate_fn=collate_fn,
    )

    for _epoch in range(1, epochs + 1):
        clf_head.train()
        for seqs, lengths, labels in train_loader:
            seqs, lengths, labels = seqs.to(dev), lengths.to(dev), labels.to(dev)
            with torch.no_grad():
                z = encoder(seqs, lengths)
            logits = clf_head(z)
            loss = criterion(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

    clf_head.eval()
    Z_test, y_te = _extract_embeddings(encoder, test_loader, dev)
    Z_tensor = torch.from_numpy(Z_test).to(dev)
    with torch.no_grad():
        preds = clf_head(Z_tensor).argmax(dim=1).cpu().numpy()
    acc = accuracy_score(y_te, preds)
    print(f"[Linear] Test accuracy: {acc:.4f} ({int(acc*len(y_te))}/{len(y_te)})")
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["svm", "linear"], default="svm")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    kwargs = dict(
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_state=args.d_state,
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        device=args.device,
    )
    if args.mode == "svm":
        train_svm(**kwargs)
    else:
        train_linear(epochs=args.epochs, lr=args.lr, **kwargs)


if __name__ == "__main__":
    main()
