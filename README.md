# Trajectory Decoding

Implements the sequence autoencoder from Dai & Le (2015) — [Semi-supervised Sequence Learning](https://arxiv.org/abs/1511.01432) — applied to continuous trajectory/motion data.

**Architecture**: Mamba SSM encoder (pure PyTorch, CPU/MPS compatible) compresses variable-length trajectories to a fixed latent vector; a symmetric Mamba decoder reconstructs the sequence. The encoder is trained unsupervised, then frozen while a linear or SVM classifier is trained on the embeddings.

**Dataset**: [UEA BasicMotions](https://timeseriesclassification.com/description.php?Dataset=BasicMotions) — 4 action classes (standing, walking, running, badminton), 6-channel IMU (accel + gyro), 100 timesteps, 40 train + 40 test samples.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

End-to-end experiment (downloads data, trains, evaluates, plots):

```bash
python scripts/run_experiment.py
```

Train only the autoencoder:

```bash
python -m src.train_ae --epochs 100 --lr 1e-3
```

Train classifiers (after autoencoder is trained):

```bash
python -m src.train_clf --mode svm
python -m src.train_clf --mode linear --epochs 50
```

## Results

Expected SVM test accuracy on BasicMotions: ≥85% after 100 epochs of autoencoder pretraining.
