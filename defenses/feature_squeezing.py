"""
defenses/feature_squeezing.py
-------------------------------
Feature squeezing defense: reduce the precision of input features to compress
the space available for adversarial perturbations (Xu et al. 2018).

Reference: Xu et al. "Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks"
           https://arxiv.org/abs/1704.01155

Usage:
    python defenses/feature_squeezing.py --model models/ids_model.pt --bits 8
    python defenses/feature_squeezing.py --model models/ids_model.pt --method median --window 3
"""
import argparse, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch, numpy as np
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("pip install torch numpy"); raise


def bit_depth_reduction(X: np.ndarray, bits: int = 8) -> np.ndarray:
    """Reduce feature precision to `bits` bit depth (squeezes perturbation space)."""
    levels = 2 ** bits
    return np.round(X * levels) / levels


def median_smoothing(X: np.ndarray, window: int = 3) -> np.ndarray:
    """Apply median filter along feature dimension for each sample."""
    from scipy.ndimage import median_filter
    squeezed = np.zeros_like(X)
    for i in range(X.shape[0]):
        squeezed[i] = median_filter(X[i], size=window)
    return squeezed


def detect_adversarial(model, X_raw: np.ndarray, threshold: float = 0.05,
                        bits: int = 8, squeeze_method: str = "bitdepth") -> np.ndarray:
    """
    Detect adversarial examples by comparing model predictions on raw vs. squeezed input.
    Prediction divergence above `threshold` flags the sample as adversarial.
    Returns boolean mask: True = flagged as adversarial.
    """
    model.eval()
    X_tensor = torch.tensor(X_raw, dtype=torch.float32)

    if squeeze_method == "bitdepth":
        X_sq = torch.tensor(bit_depth_reduction(X_raw, bits), dtype=torch.float32)
    else:
        X_sq = torch.tensor(median_smoothing(X_raw), dtype=torch.float32)

    with torch.no_grad():
        probs_raw = torch.softmax(model(X_tensor), dim=1).numpy()
        probs_sq  = torch.softmax(model(X_sq),     dim=1).numpy()

    # L1 distance between probability distributions
    divergence = np.abs(probs_raw - probs_sq).sum(axis=1)
    return divergence > threshold


def evaluate_squeezed(model, X: np.ndarray, y: np.ndarray,
                       bits: int = 8) -> dict:
    """Evaluate accuracy after applying bit-depth reduction squeezing."""
    model.eval()
    X_sq = bit_depth_reduction(X, bits)
    ds = TensorDataset(torch.tensor(X_sq, dtype=torch.float32),
                       torch.tensor(y,  dtype=torch.long))
    loader = DataLoader(ds, batch_size=256)
    correct, total = 0, 0
    with torch.no_grad():
        for Xb, yb in loader:
            preds = model(Xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total   += yb.size(0)
    return {"bits": bits, "accuracy": correct / total, "samples": total}


def main():
    parser = argparse.ArgumentParser(description="Feature Squeezing Defense")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data",  required=True)
    parser.add_argument("--bits",  type=int, default=8, help="Bit depth for reduction")
    parser.add_argument("--method", choices=["bitdepth", "median"], default="bitdepth")
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="Divergence threshold for adversarial detection")
    args = parser.parse_args()

    from train_ids_model import IDSNeuralNet
    from nsl_kdd_loader import load_nsl_kdd
    ck = torch.load(args.model, map_location="cpu")
    model = IDSNeuralNet(ck["n_features"], ck["n_classes"])
    model.load_state_dict(ck["model_state_dict"])
    _, _, X_val, y_val, _ = load_nsl_kdd(args.data)
    result = evaluate_squeezed(model, X_val, y_val, args.bits)
    print(json.dumps(result, indent=2))
    print(f"\n[*] Feature squeezing ({args.bits}-bit) accuracy: {result['accuracy']:.1%}")
    print(f"    Use detect_adversarial() at inference time with threshold={args.threshold}")

if __name__ == "__main__": main()
