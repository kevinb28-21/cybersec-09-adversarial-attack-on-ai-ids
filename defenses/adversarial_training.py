"""
defenses/adversarial_training.py
----------------------------------
Adversarial training defense: augment training data with adversarial examples
so the model learns to classify them correctly. The most effective and widely
studied defense against adversarial perturbations (Madry et al. 2018).

Reference: Madry et al. "Towards Deep Learning Models Resistant to Adversarial Attacks"
           https://arxiv.org/abs/1706.06083

Usage:
    python defenses/adversarial_training.py \
        --model models/ids_model.pt \
        --data data/KDDTrain+.txt \
        --epochs 30 \
        --output models/ids_adv_trained.pt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import numpy as np
except ImportError:
    print("pip install torch numpy")
    raise


def pgd_attack(model: nn.Module, X: torch.Tensor, y: torch.Tensor,
               epsilon: float = 0.1, alpha: float = 0.01,
               steps: int = 10) -> torch.Tensor:
    """
    PGD (Projected Gradient Descent) adversarial example generation.
    Used during adversarial training to generate hard examples on-the-fly.

    Args:
        model: The neural network IDS model.
        X: Input tensor (batch of network feature vectors).
        y: True labels.
        epsilon: Maximum L-inf perturbation budget.
        alpha: Step size.
        steps: Number of PGD iterations.

    Returns:
        Adversarially perturbed input tensor X_adv.
    """
    model.eval()
    X_adv = X.clone().detach().requires_grad_(True)
    # Random start within epsilon ball (improves coverage)
    X_adv = X_adv + torch.empty_like(X_adv).uniform_(-epsilon, epsilon)
    X_adv = torch.clamp(X_adv, 0, 1).detach()

    criterion = nn.CrossEntropyLoss()

    for _ in range(steps):
        X_adv.requires_grad_(True)
        outputs = model(X_adv)
        loss = criterion(outputs, y)
        model.zero_grad()
        loss.backward()

        # Gradient sign step
        with torch.no_grad():
            X_adv = X_adv + alpha * X_adv.grad.sign()
            # Project back into epsilon ball around original X
            delta = torch.clamp(X_adv - X, min=-epsilon, max=epsilon)
            X_adv = torch.clamp(X + delta, 0, 1)

    return X_adv.detach()


def adversarial_training_epoch(model: nn.Module, loader: DataLoader,
                               optimizer: optim.Optimizer,
                               criterion: nn.Module,
                               epsilon: float = 0.1,
                               pgd_steps: int = 7,
                               adv_ratio: float = 0.5) -> tuple[float, float]:
    """
    One epoch of adversarial training.
    For each batch, generates adversarial examples and mixes them with clean examples.

    Args:
        adv_ratio: Fraction of each batch that should be adversarial examples.

    Returns:
        (avg_loss, accuracy)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        batch_size = X_batch.size(0)
        split = int(batch_size * adv_ratio)

        # Generate adversarial examples for the first `split` samples
        if split > 0:
            X_clean = X_batch[:split]
            y_clean = y_batch[:split]
            X_adv = pgd_attack(model, X_clean, y_clean, epsilon=epsilon, steps=pgd_steps)
            # Recombine: adversarial + clean
            X_mixed = torch.cat([X_adv, X_batch[split:]], dim=0)
            y_mixed = y_batch  # Labels unchanged
        else:
            X_mixed = X_batch
            y_mixed = y_batch

        model.train()
        optimizer.zero_grad()
        outputs = model(X_mixed)
        loss = criterion(outputs, y_mixed)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == y_mixed).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """Evaluate accuracy on a DataLoader."""
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for X_batch, y_batch in loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item() * X_batch.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

    return total_loss / total, correct / total


def train(model_path: str, data_path: str, output_path: str,
          epochs: int = 30, batch_size: int = 256,
          lr: float = 1e-3, epsilon: float = 0.1,
          pgd_steps: int = 7, adv_ratio: float = 0.5):
    """Full adversarial training run."""
    from train_ids_model import IDSNeuralNet
    from nsl_kdd_loader import load_nsl_kdd

    print(f"[*] Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu")
    n_features = checkpoint.get("n_features", 41)
    n_classes  = checkpoint.get("n_classes", 5)

    model = IDSNeuralNet(n_features, n_classes)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"[*] Loading training data from {data_path}")
    X_train, y_train, X_val, y_val, _ = load_nsl_kdd(data_path)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n[*] Adversarial Training — {epochs} epochs (epsilon={epsilon}, PGD steps={pgd_steps}, adv_ratio={adv_ratio})")
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>10}")
    print("-" * 55)

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = adversarial_training_epoch(
            model, train_loader, optimizer, criterion, epsilon, pgd_steps, adv_ratio
        )
        val_loss, val_acc = evaluate(model, val_loader)
        scheduler.step()

        print(f"{epoch:>6} {train_loss:>12.4f} {train_acc:>9.1%} {val_loss:>10.4f} {val_acc:>9.1%}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "n_features": n_features,
                "n_classes": n_classes,
                "defense": "adversarial_training",
                "defense_params": {"epsilon": epsilon, "pgd_steps": pgd_steps, "adv_ratio": adv_ratio},
            }, output_path)

    print(f"\n[+] Best val accuracy: {best_val_acc:.1%}")
    print(f"[+] Model saved to {output_path}")
    return best_val_acc


def main():
    parser = argparse.ArgumentParser(description="Adversarial Training Defense for IDS")
    parser.add_argument("--model", required=True, help="Path to baseline .pt model")
    parser.add_argument("--data", required=True, help="Path to NSL-KDD training data")
    parser.add_argument("--output", default="models/ids_adv_trained.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epsilon", type=float, default=0.1, help="L-inf perturbation budget")
    parser.add_argument("--pgd-steps", type=int, default=7, help="PGD steps during training")
    parser.add_argument("--adv-ratio", type=float, default=0.5, help="Fraction of batch that is adversarial")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    train(
        args.model, args.data, args.output,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, epsilon=args.epsilon,
        pgd_steps=args.pgd_steps, adv_ratio=args.adv_ratio,
    )


if __name__ == "__main__":
    main()
