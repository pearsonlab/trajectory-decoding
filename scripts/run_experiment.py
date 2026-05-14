"""End-to-end experiment: download data, pretrain autoencoder, evaluate classifiers, plot."""

import sys
from pathlib import Path

# allow running as `python scripts/run_experiment.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader

from src.data import CLASSES, TrajectoryDataset, collate_fn, load_basic_motions
from src.model import SequenceAutoencoder
from src.train_ae import train as train_autoencoder
from src.train_clf import _extract_embeddings, train_linear, train_svm


def plot_reconstructions(model: SequenceAutoencoder, X: np.ndarray, y: np.ndarray, device, save_path="reconstructions.png"):
    """Plot one sample per class: original vs reconstruction."""
    model.eval()
    fig, axes = plt.subplots(len(CLASSES), 2, figsize=(12, 3 * len(CLASSES)))
    fig.suptitle("Reconstruction quality per class (channel 0)")

    for cls_idx, cls_name in enumerate(CLASSES):
        mask = y == cls_idx
        if not mask.any():
            continue
        sample = X[mask][0:1]  # (1, T, C)
        seq_t = torch.from_numpy(sample).to(device)
        length = torch.tensor([sample.shape[1]], device=device)
        with torch.no_grad():
            x_hat, _ = model(seq_t, length)
        orig = sample[0, :, 0]
        recon = x_hat[0, :, 0].cpu().numpy()
        ax_orig, ax_recon = axes[cls_idx]
        ax_orig.plot(orig)
        ax_orig.set_title(f"{cls_name} — original")
        ax_recon.plot(recon)
        ax_recon.set_title(f"{cls_name} — reconstruction")

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    print(f"Saved reconstructions → {save_path}")
    plt.close()


def plot_pca(encoder, X_all: np.ndarray, y_all: np.ndarray, device, save_path="embeddings_pca.png"):
    """PCA of encoder embeddings, coloured by class."""
    ds = TrajectoryDataset(X_all, y_all)
    loader = DataLoader(ds, batch_size=80, collate_fn=collate_fn)
    Z, y = _extract_embeddings(encoder, loader, device)

    pca = PCA(n_components=2)
    Z2 = pca.fit_transform(Z)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for cls_idx, cls_name in enumerate(CLASSES):
        mask = y == cls_idx
        ax.scatter(Z2[mask, 0], Z2[mask, 1], label=cls_name, color=colors[cls_idx], alpha=0.8, edgecolors="k", linewidths=0.5)
    ax.set_title("PCA of encoder embeddings")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    print(f"Saved PCA plot   → {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs_ae", type=int, default=100)
    parser.add_argument("--epochs_clf", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip_ae_train", action="store_true",
                        help="Load existing autoencoder checkpoint instead of retraining")
    args = parser.parse_args()

    device_str = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_str)
    print(f"Device: {device}")

    common = dict(
        d_model=args.d_model, n_layers=args.n_layers, d_state=args.d_state,
        data_dir=args.data_dir, ckpt_dir=args.ckpt_dir, device=device_str,
    )

    # --- Step 1: train autoencoder ---
    X_train, y_train, X_test, y_test = load_basic_motions(args.data_dir)
    input_dim = X_train.shape[-1]

    if args.skip_ae_train:
        from pathlib import Path as P
        ae_path = P(args.ckpt_dir) / "autoencoder.pt"
        model = SequenceAutoencoder(input_dim=input_dim, d_model=args.d_model, n_layers=args.n_layers, d_state=args.d_state).to(device)
        model.load_state_dict(torch.load(ae_path, map_location=device))
        print(f"Loaded autoencoder from {ae_path}")
    else:
        model = train_autoencoder(
            epochs=args.epochs_ae, lr=args.lr, **common,
        )

    # --- Step 2: evaluate classifiers ---
    print("\n--- SVM classifier ---")
    svm_acc = train_svm(**common)

    print("\n--- Linear classifier ---")
    lin_acc = train_linear(epochs=args.epochs_clf, lr=args.lr, **common)

    print(f"\nSummary  SVM={svm_acc:.1%}  Linear={lin_acc:.1%}")

    # --- Step 3: plots ---
    X_all = np.concatenate([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    plot_reconstructions(model, X_all, y_all, device)
    plot_pca(model.encoder, X_all, y_all, device)


if __name__ == "__main__":
    main()
