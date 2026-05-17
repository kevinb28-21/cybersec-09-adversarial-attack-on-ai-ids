"""
notebooks/analysis.py
-----------------------
Comparative analysis: baseline IDS vs. defense-hardened variants.
Loads multiple model checkpoints, evaluates clean accuracy and
adversarial evasion rate, and prints a summary table.

Usage:
    python notebooks/analysis.py --data data/KDDTrain+.txt --models-dir models/
"""

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch
    import numpy as np
except ImportError:
    print("pip install torch numpy")
    raise

from train_ids_model import IDSNeuralNet
from nsl_kdd_loader import load_nsl_kdd


def load_model(path: str) -> tuple[IDSNeuralNet, dict]:
    ck = torch.load(path, map_location="cpu")
    model = IDSNeuralNet(ck["n_features"], ck["n_classes"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


def accuracy(model: IDSNeuralNet, X: np.ndarray, y: np.ndarray) -> float:
    """Clean accuracy on a dataset."""
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    with torch.no_grad():
        preds = model(X_t).argmax(dim=1)
    return (preds == y_t).float().mean().item()


def fgsm_accuracy(model: IDSNeuralNet, X: np.ndarray, y: np.ndarray,
                   epsilon: float = 0.1) -> float:
    """Accuracy on FGSM-perturbed inputs — measures adversarial robustness."""
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    y_t = torch.tensor(y, dtype=torch.long)
    criterion = torch.nn.CrossEntropyLoss()
    outputs = model(X_t)
    loss = criterion(outputs, y_t)
    loss.backward()
    with torch.no_grad():
        X_adv = X_t + epsilon * X_t.grad.sign()
        X_adv = torch.clamp(X_adv, 0, 1)
        preds_adv = model(X_adv).argmax(dim=1)
    return (preds_adv == y_t).float().mean().item()


def analyze_all(data_path: str, models_dir: str, epsilon: float = 0.1):
    """Load all models in models_dir and print comparison table."""
    _, _, X_val, y_val, _ = load_nsl_kdd(data_path)
    model_paths = sorted(glob.glob(f"{models_dir}/*.pt"))

    if not model_paths:
        print(f"[!] No .pt model files found in {models_dir}")
        print("    Train models first: python train_ids_model.py")
        return

    print(f"\n{'Model':<40} {'Clean Acc':>10} {'FGSM Acc':>10} {'Evasion Rate':>14} {'Defense':<25}")
    print("-" * 105)

    results = []
    for path in model_paths:
        model, ck = load_model(path)
        clean_acc = accuracy(model, X_val, y_val)
        adv_acc   = fgsm_accuracy(model, X_val, y_val, epsilon)
        evasion   = 1.0 - adv_acc  # fraction of adversarial inputs that evade detection
        defense   = ck.get("defense", "baseline")
        name      = Path(path).stem

        results.append({
            "name": name, "clean_acc": clean_acc,
            "adv_acc": adv_acc, "evasion_rate": evasion, "defense": defense,
        })
        print(f"{name:<40} {clean_acc:>9.1%} {adv_acc:>9.1%} {evasion:>13.1%} {defense:<25}")

    print("\nKey:")
    print("  Clean Acc    — accuracy on unmodified test data")
    print("  FGSM Acc     — accuracy on FGSM-perturbed inputs (epsilon={:.2f})".format(epsilon))
    print("  Evasion Rate — fraction of adversarial inputs that evade detection (lower is better)")

    if results:
        best = min(results, key=lambda r: r["evasion_rate"])
        worst = max(results, key=lambda r: r["evasion_rate"])
        print(f"\n  Best  robustness: {best['name']} (evasion={best['evasion_rate']:.1%})")
        print(f"  Worst robustness: {worst['name']} (evasion={worst['evasion_rate']:.1%})")
        improvement = worst["evasion_rate"] - best["evasion_rate"]
        print(f"  Defense improvement: {improvement:.1%} reduction in evasion rate")

    return results


def main():
    parser = argparse.ArgumentParser(description="IDS Defense Comparison Analysis")
    parser.add_argument("--data", required=True, help="Path to NSL-KDD data")
    parser.add_argument("--models-dir", default="models/")
    parser.add_argument("--epsilon", type=float, default=0.1)
    args = parser.parse_args()

    analyze_all(args.data, args.models_dir, args.epsilon)


if __name__ == "__main__":
    main()
