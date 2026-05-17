"""
Train an AI-Based Intrusion Detection System (IDS) on NSL-KDD
==============================================================
Implements a multi-layer neural network classifier using PyTorch.
Supports binary classification (normal vs. attack) and 5-class classification
(normal, DoS, Probe, R2L, U2R).

Usage:
    python train_ids_model.py --data data/sample_nsl_kdd.csv --epochs 50
    python train_ids_model.py --train KDDTrain+.csv --test KDDTest+.csv --multiclass
"""

import os
import sys
import argparse
import logging
import time
import json
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score
)

from nsl_kdd_loader import load_nsl_kdd, NSLKDDLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ==============================================================
# Model Architectures
# ==============================================================

class IDSNeuralNet(nn.Module):
    """
    Deep neural network for intrusion detection.

    Architecture:
        Input -> FC(256) -> BN -> ReLU -> Dropout
               -> FC(128) -> BN -> ReLU -> Dropout
               -> FC(64)  -> BN -> ReLU -> Dropout
               -> FC(32)  -> ReLU
               -> FC(n_classes)

    Designed to be robust to adversarial perturbations via
    batch normalisation and dropout regularisation.
    """

    def __init__(self, n_features: int, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes

        self.network = nn.Sequential(
            # Block 1
            nn.Linear(n_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            # Block 2
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            # Block 3
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            # Block 4
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            # Output
            nn.Linear(32, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate layer activations (feature embeddings)."""
        layers = list(self.network.children())
        embedding_layers = nn.Sequential(*layers[:-1])
        return embedding_layers(x)


class IDSResNet(nn.Module):
    """
    Residual network variant for IDS. Uses skip connections for deeper representation.
    Better for gradient-based attacks (cleaner gradients).
    """

    def __init__(self, n_features: int, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes

        self.input_proj = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )

        self.res_block1 = self._make_res_block(128, 128, dropout)
        self.res_block2 = self._make_res_block(128, 64, dropout, downsample=True)
        self.res_block3 = self._make_res_block(64, 32, dropout, downsample=True)

        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, n_classes),
        )

    @staticmethod
    def _make_res_block(in_dim, out_dim, dropout, downsample=False):
        block = nn.ModuleList([
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
        ])
        if downsample:
            block.append(nn.Linear(in_dim, out_dim))
        return block

    def _forward_res(self, x, block):
        identity = x
        has_downsample = len(block) == 7

        out = block[0](x)
        out = block[1](out)
        out = block[2](out)
        out = block[3](out)
        out = block[4](out)
        out = block[5](out)

        if has_downsample:
            identity = block[6](identity)

        return torch.relu(out + identity)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self._forward_res(x, self.res_block1)
        x = self._forward_res(x, self.res_block2)
        x = self._forward_res(x, self.res_block3)
        return self.classifier(x)


# ==============================================================
# Training utilities
# ==============================================================

def make_data_loaders(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    batch_size: int = 256,
    balance: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Create PyTorch DataLoaders with optional class balancing."""
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_v = torch.tensor(X_val, dtype=torch.float32)
    y_v = torch.tensor(y_val, dtype=torch.long)

    train_dataset = TensorDataset(X_tr, y_tr)
    val_dataset = TensorDataset(X_v, y_v)

    if balance:
        class_counts = np.bincount(y_train)
        weights = 1.0 / class_counts[y_train]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.float32),
            num_samples=len(weights),
            replacement=True,
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False)
    return train_loader, val_loader


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: Optional[float] = None
        self.should_stop = False
        self.best_state: Optional[Dict] = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        score = -val_loss
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * X_batch.size(0)

        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    n_classes = all_probs.shape[1]
    results = {
        "loss": total_loss / len(all_labels),
        "accuracy": (all_preds == all_labels).mean(),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "preds": all_preds,
        "labels": all_labels,
        "probs": all_probs,
    }

    if n_classes == 2:
        try:
            results["roc_auc"] = roc_auc_score(all_labels, all_probs[:, 1])
        except Exception:
            results["roc_auc"] = float("nan")

    return results


# ==============================================================
# Main training pipeline
# ==============================================================

def train(args: argparse.Namespace) -> IDSNeuralNet:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ---- Data loading ----
    logger.info("Loading and preprocessing NSL-KDD dataset...")
    binary = not args.multiclass
    data = load_nsl_kdd(
        train_path=args.data if args.data else args.train,
        test_path=args.test if hasattr(args, "test") and args.test else None,
        binary=binary,
        scaler=args.scaler,
        has_header=not args.no_header,
    )
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    loader_obj: NSLKDDLoader = data["loader"]

    n_features = X_train.shape[1]
    n_classes = loader_obj.n_classes_
    logger.info(f"Features: {n_features}, Classes: {n_classes}")
    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # ---- Model ----
    if args.arch == "resnet":
        model = IDSResNet(n_features=n_features, n_classes=n_classes, dropout=args.dropout)
    else:
        model = IDSNeuralNet(n_features=n_features, n_classes=n_classes, dropout=args.dropout)

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {type(model).__name__} | Parameters: {total_params:,}")

    # ---- Loss and optimizer ----
    class_counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    class_weights = torch.tensor(1.0 / (class_counts + 1e-6), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # AMP scaler for GPU
    amp_scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # ---- DataLoaders ----
    train_loader, val_loader = make_data_loaders(
        X_train, y_train, X_val, y_val,
        batch_size=args.batch_size, balance=args.balance,
    )

    # ---- Training loop ----
    early_stop = EarlyStopping(patience=args.patience)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_val_f1 = 0.0
    start_time = time.time()

    logger.info(f"Starting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, amp_scaler
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_weighted"])

        if val_metrics["f1_weighted"] > best_val_f1:
            best_val_f1 = val_metrics["f1_weighted"]

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"Train loss: {train_loss:.4f} acc: {train_acc:.4f} | "
                f"Val loss: {val_metrics['loss']:.4f} acc: {val_metrics['accuracy']:.4f} "
                f"F1: {val_metrics['f1_weighted']:.4f}"
            )

        if early_stop.step(val_metrics["loss"], model):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - start_time
    logger.info(f"Training complete in {elapsed:.1f}s | Best val F1: {best_val_f1:.4f}")

    # Restore best weights
    if early_stop.best_state:
        model.load_state_dict(early_stop.best_state)

    # ---- Final test evaluation ----
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)
    test_dataset = TensorDataset(X_test_t, y_test_t)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size * 2, shuffle=False)
    test_metrics = evaluate(model, test_loader, criterion, device)

    logger.info("\n" + "=" * 60)
    logger.info("TEST SET RESULTS")
    logger.info("=" * 60)
    logger.info(f"Accuracy  : {test_metrics['accuracy']:.4f}")
    logger.info(f"F1 (macro): {test_metrics['f1_macro']:.4f}")
    logger.info(f"F1 (wt'd) : {test_metrics['f1_weighted']:.4f}")
    if "roc_auc" in test_metrics:
        logger.info(f"ROC-AUC   : {test_metrics['roc_auc']:.4f}")
    logger.info("\nClassification Report:")
    logger.info(
        classification_report(
            test_metrics["labels"], test_metrics["preds"],
            target_names=loader_obj.class_names_,
            zero_division=0,
        )
    )
    logger.info("Confusion Matrix:")
    logger.info(str(confusion_matrix(test_metrics["labels"], test_metrics["preds"])))

    # ---- Save model ----
    os.makedirs(args.save_dir, exist_ok=True)
    model_path = os.path.join(args.save_dir, "ids_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_class": type(model).__name__,
        "n_features": n_features,
        "n_classes": n_classes,
        "binary": binary,
        "class_names": loader_obj.class_names_,
        "feature_names": loader_obj.feature_names_,
        "scaler_type": args.scaler,
        "dropout": args.dropout,
        "arch": args.arch,
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_f1_weighted": float(test_metrics["f1_weighted"]),
    }, model_path)

    # Save loader for later use (sklearn scalers via joblib)
    import joblib
    joblib.dump(loader_obj, os.path.join(args.save_dir, "ids_loader.joblib"))

    # Save training history
    history_path = os.path.join(args.save_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Model saved to: {model_path}")
    logger.info(f"Loader saved to: {os.path.join(args.save_dir, 'ids_loader.joblib')}")
    logger.info(f"History saved to: {history_path}")

    return model


def load_trained_model(save_dir: str, device: Optional[torch.device] = None) -> Tuple[nn.Module, Dict]:
    """Load a previously trained IDS model from disk."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(os.path.join(save_dir, "ids_model.pt"), map_location=device)

    arch = checkpoint.get("arch", "mlp")
    n_features = checkpoint["n_features"]
    n_classes = checkpoint["n_classes"]
    dropout = checkpoint.get("dropout", 0.3)

    if arch == "resnet":
        model = IDSResNet(n_features=n_features, n_classes=n_classes, dropout=dropout)
    else:
        model = IDSNeuralNet(n_features=n_features, n_classes=n_classes, dropout=dropout)

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    import joblib
    loader_obj = joblib.load(os.path.join(save_dir, "ids_loader.joblib"))

    return model, {"checkpoint": checkpoint, "loader": loader_obj}


# ==============================================================
# Entry point
# ==============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train AI-based IDS on NSL-KDD")
    # Data
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--data", type=str, default="data/sample_nsl_kdd.csv",
                            help="Single CSV file (train+val+test split internally)")
    parser.add_argument("--train", type=str, help="Training CSV (use with --test)")
    parser.add_argument("--test", type=str, help="Test CSV (use with --train)")
    parser.add_argument("--no-header", action="store_true", help="CSV has no header row")
    parser.add_argument("--multiclass", action="store_true",
                        help="5-class classification (default: binary)")
    parser.add_argument("--scaler", choices=["standard", "minmax", "none"], default="standard")
    # Model
    parser.add_argument("--arch", choices=["mlp", "resnet"], default="mlp")
    parser.add_argument("--dropout", type=float, default=0.3)
    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--balance", action="store_true", default=True,
                        help="Use weighted sampling to balance classes")
    parser.add_argument("--no-balance", dest="balance", action="store_false")
    # Output
    parser.add_argument("--save-dir", type=str, default="saved_models")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
