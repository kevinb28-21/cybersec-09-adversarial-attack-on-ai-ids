"""
defenses/ensemble_defense.py
------------------------------
Ensemble defense: train N independently initialized IDS models and aggregate
predictions via majority vote. Increases adversarial robustness because
adversarial examples that fool one model are less likely to fool all of them.

Reference: Lakshminarayanan et al. "Simple and Scalable Predictive Uncertainty Estimation
           using Deep Ensembles" (NeurIPS 2017)

Usage:
    python defenses/ensemble_defense.py --data data/KDDTrain+.txt --n-models 5
    python defenses/ensemble_defense.py --models-dir models/ --n-models 5 --eval-only
"""
import argparse, glob, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch, torch.nn as nn, torch.optim as optim, numpy as np
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("pip install torch numpy"); raise


def majority_vote(predictions: list[torch.Tensor]) -> torch.Tensor:
    """
    Aggregate predictions from N models via majority vote.
    predictions: list of (N_samples,) class index tensors, one per model.
    Returns (N_samples,) tensor of final predictions.
    """
    stacked = torch.stack(predictions, dim=1)  # (N_samples, N_models)
    votes, _ = torch.mode(stacked, dim=1)
    return votes


def soft_ensemble(probs_list: list[torch.Tensor]) -> torch.Tensor:
    """Average probability distributions then take argmax."""
    avg_probs = torch.mean(torch.stack(probs_list, dim=0), dim=0)
    return avg_probs.argmax(dim=1)


def evaluate_ensemble(model_paths: list[str], X: np.ndarray, y: np.ndarray,
                       mode: str = "soft") -> dict:
    """Load N models and evaluate ensemble accuracy."""
    from train_ids_model import IDSNeuralNet
    models, probs_all = [], []

    for path in model_paths:
        ck = torch.load(path, map_location="cpu")
        m  = IDSNeuralNet(ck["n_features"], ck["n_classes"])
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        models.append(m)

    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        for m in models:
            probs_all.append(torch.softmax(m(X_t), dim=1))

    y_t    = torch.tensor(y, dtype=torch.long)
    preds  = soft_ensemble(probs_all) if mode == "soft" else majority_vote(
        [p.argmax(dim=1) for p in probs_all]
    )
    acc = (preds == y_t).float().mean().item()
    return {"n_models": len(models), "mode": mode, "accuracy": acc}


def main():
    parser = argparse.ArgumentParser(description="Ensemble Defense for Adversarial Robustness")
    parser.add_argument("--models-dir", default="models/", help="Directory containing .pt model files")
    parser.add_argument("--data",  required=True)
    parser.add_argument("--n-models", type=int, default=5)
    parser.add_argument("--mode", choices=["soft", "vote"], default="soft")
    args = parser.parse_args()

    from nsl_kdd_loader import load_nsl_kdd
    model_paths = sorted(glob.glob(f"{args.models_dir}/*.pt"))[:args.n_models]
    if not model_paths:
        print(f"[ERROR] No .pt files found in {args.models_dir}")
        print("        Train models first with: python train_ids_model.py --seed 0..4")
        return

    _, _, X_val, y_val, _ = load_nsl_kdd(args.data)
    result = evaluate_ensemble(model_paths, X_val, y_val, args.mode)
    print(f"[*] Ensemble ({result['n_models']} models, {result['mode']} aggregation)")
    print(f"    Validation accuracy: {result['accuracy']:.1%}")
    print(f"\n    Tip: Each model should be trained independently (different random seeds).")
    print(f"         Run: python train_ids_model.py --seed <N> --output models/ids_seed_<N>.pt")

if __name__ == "__main__": main()
