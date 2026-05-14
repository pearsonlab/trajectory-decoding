"""Unsupervised autoencoder pretraining (labels not used)."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from .data import TrajectoryDataset, collate_fn, load_basic_motions
from .model import SequenceAutoencoder, masked_mse_loss


def train(
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 16,
    d_model: int = 32,
    n_layers: int = 2,
    d_state: int = 16,
    data_dir: str = "data",
    ckpt_dir: str = "checkpoints",
    device: str | None = None,
) -> SequenceAutoencoder:
    device_str = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    dev = torch.device(device_str)
    print(f"Using device: {dev}")

    X_train, y_train, X_test, y_test = load_basic_motions(data_dir)
    input_dim = X_train.shape[-1]

    # use all 80 samples for unsupervised pretraining
    ds_train = TrajectoryDataset(X_train, y_train)
    ds_test = TrajectoryDataset(X_test, y_test)
    loader = DataLoader(
        ConcatDataset([ds_train, ds_test]),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    model = SequenceAutoencoder(
        input_dim=input_dim,
        d_model=d_model,
        n_layers=n_layers,
        d_state=d_state,
    ).to(dev)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for seqs, lengths, _ in loader:
            seqs, lengths = seqs.to(dev), lengths.to(dev)
            x_hat, _ = model(seqs, lengths)
            loss = masked_mse_loss(x_hat, seqs, lengths)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{epochs}  loss={total_loss/len(loader):.6f}")

    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    ae_path = Path(ckpt_dir) / "autoencoder.pt"
    enc_path = Path(ckpt_dir) / "encoder.pt"
    torch.save(model.state_dict(), ae_path)
    torch.save(model.encoder.state_dict(), enc_path)
    print(f"Saved autoencoder → {ae_path}")
    print(f"Saved encoder     → {enc_path}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
