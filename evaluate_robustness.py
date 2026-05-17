"""
Robustness Evaluation Framework for AI-Based IDS
=================================================
Provides comprehensive metrics and reporting for adversarial attack evaluation:

  - Attack Success Rate (ASR): fraction of examples successfully fooled
  - Detection Evasion Rate (DER): fraction of attacks that evade detection
  - Perturbation magnitude: L0, L1, L2, L-inf norms
  - Per-class breakdown of attack success
  - Comparative table across multiple attacks
  - Confidence / probability shift analysis
  - Transferability analysis (attack trained on model A, tested on model B)

Usage:
    python evaluate_robustness.py --model-dir saved_models --data data/sample_nsl_kdd.csv
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ==============================================================
# Metric data structures
# ==============================================================

@dataclass
class PerturbationMetrics:
    """Norms measuring how much the input was changed."""
    l0_mean: float = 0.0      # Fraction of coordinates changed
    l0_max: float = 0.0
    l1_mean: float = 0.0
    l1_max: float = 0.0
    l2_mean: float = 0.0
    l2_max: float = 0.0
    linf_mean: float = 0.0
    linf_max: float = 0.0

    @classmethod
    def compute(cls, X_orig: np.ndarray, X_adv: np.ndarray, tol: float = 1e-6) -> "PerturbationMetrics":
        delta = X_adv - X_orig
        l0 = (np.abs(delta) > tol).mean(axis=1)
        l1 = np.abs(delta).sum(axis=1)
        l2 = np.linalg.norm(delta, axis=1)
        linf = np.abs(delta).max(axis=1)
        return cls(
            l0_mean=float(l0.mean()), l0_max=float(l0.max()),
            l1_mean=float(l1.mean()), l1_max=float(l1.max()),
            l2_mean=float(l2.mean()), l2_max=float(l2.max()),
            linf_mean=float(linf.mean()), linf_max=float(linf.max()),
        )


@dataclass
class AttackResult:
    """Full evaluation result for a single attack method."""
    attack_name: str
    n_samples: int = 0

    # Core metrics
    attack_success_rate: float = 0.0         # ASR: fraction of inputs misclassified after attack
    detection_evasion_rate: float = 0.0      # Fraction of attack traffic that evades detection (classified as normal)
    clean_accuracy: float = 0.0             # Accuracy on clean inputs
    adversarial_accuracy: float = 0.0       # Accuracy on adversarial inputs

    # Perturbation norms
    perturbation: PerturbationMetrics = field(default_factory=PerturbationMetrics)

    # Per-class ASR
    per_class_asr: Dict[str, float] = field(default_factory=dict)

    # Confidence shift
    mean_confidence_clean: float = 0.0
    mean_confidence_adv: float = 0.0
    confidence_drop: float = 0.0

    # Success per epsilon (for epsilon-sweep experiments)
    epsilon_sweep: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["perturbation"] = asdict(self.perturbation)
        return d

    def summary(self) -> str:
        lines = [
            f"\n{'='*60}",
            f"Attack: {self.attack_name.upper()}",
            f"{'='*60}",
            f"  Samples evaluated    : {self.n_samples}",
            f"  Clean accuracy       : {self.clean_accuracy:.4f}",
            f"  Adversarial accuracy : {self.adversarial_accuracy:.4f}",
            f"  Attack Success Rate  : {self.attack_success_rate:.4f}",
            f"  Detection Evasion    : {self.detection_evasion_rate:.4f}",
            f"  Confidence (clean)   : {self.mean_confidence_clean:.4f}",
            f"  Confidence (adv)     : {self.mean_confidence_adv:.4f}",
            f"  --- Perturbation ---",
            f"  L0  (mean/max)       : {self.perturbation.l0_mean:.4f} / {self.perturbation.l0_max:.4f}",
            f"  L1  (mean/max)       : {self.perturbation.l1_mean:.4f} / {self.perturbation.l1_max:.4f}",
            f"  L2  (mean/max)       : {self.perturbation.l2_mean:.4f} / {self.perturbation.l2_max:.4f}",
            f"  Linf (mean/max)      : {self.perturbation.linf_mean:.4f} / {self.perturbation.linf_max:.4f}",
        ]
        if self.per_class_asr:
            lines.append(f"  --- Per-class ASR ---")
            for cls, asr in self.per_class_asr.items():
                lines.append(f"    {cls:15s}: {asr:.4f}")
        return "\n".join(lines)


# ==============================================================
# Core evaluator
# ==============================================================

class RobustnessEvaluator:
    """
    Evaluates IDS model robustness against adversarial attacks.

    Parameters
    ----------
    model : nn.Module
        The trained IDS model (eval mode)
    class_names : list of str
        Class labels, e.g. ['normal', 'attack'] or ['normal', 'dos', 'probe', 'r2l', 'u2r']
    device : str
        'cpu' or 'cuda'
    attack_class_idx : int
        Index of the "attack" class (for evasion rate calculation). Default 1.
    normal_class_idx : int
        Index of the "normal" class. Default 0.
    batch_size : int
        Inference batch size.
    """

    def __init__(
        self,
        model: nn.Module,
        class_names: List[str],
        device: str = "cpu",
        attack_class_idx: int = 1,
        normal_class_idx: int = 0,
        batch_size: int = 512,
    ):
        self.model = model
        self.class_names = class_names
        self.device = torch.device(device)
        self.attack_class_idx = attack_class_idx
        self.normal_class_idx = normal_class_idx
        self.batch_size = batch_size
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def _predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run model inference. Returns (preds, probs)."""
        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        all_preds, all_probs = [], []
        for (batch,) in loader:
            batch = batch.to(self.device)
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
        return np.array(all_preds), np.array(all_probs)

    def evaluate_attack(
        self,
        attack_name: str,
        X_clean: np.ndarray,
        X_adv: np.ndarray,
        y_true: np.ndarray,
    ) -> AttackResult:
        """
        Full evaluation of one attack's adversarial examples.

        Parameters
        ----------
        attack_name : str
        X_clean  : original test inputs  (N, D)
        X_adv    : adversarial inputs    (N, D)
        y_true   : true labels           (N,)

        Returns
        -------
        AttackResult
        """
        result = AttackResult(attack_name=attack_name, n_samples=len(X_clean))

        # Predictions on clean and adversarial inputs
        preds_clean, probs_clean = self._predict(X_clean)
        preds_adv, probs_adv = self._predict(X_adv)

        # Core accuracy
        result.clean_accuracy = float((preds_clean == y_true).mean())
        result.adversarial_accuracy = float((preds_adv == y_true).mean())

        # Attack success rate (ASR): originally correct, now wrong
        correctly_classified = preds_clean == y_true
        fooled = (preds_adv != y_true) & correctly_classified
        result.attack_success_rate = float(fooled.sum() / max(correctly_classified.sum(), 1))

        # Detection Evasion Rate:
        # Among true attack samples, how many are classified as "normal" post-attack?
        attack_mask = y_true == self.attack_class_idx
        if attack_mask.sum() > 0:
            evaded = preds_adv[attack_mask] == self.normal_class_idx
            result.detection_evasion_rate = float(evaded.mean())
        else:
            # For multi-class: attacks evade if classified as any non-attack class
            attack_mask = y_true != self.normal_class_idx
            if attack_mask.sum() > 0:
                evaded = preds_adv[attack_mask] == self.normal_class_idx
                result.detection_evasion_rate = float(evaded.mean())

        # Perturbation norms
        result.perturbation = PerturbationMetrics.compute(X_clean, X_adv)

        # Per-class ASR
        for i, cls_name in enumerate(self.class_names):
            cls_mask = (y_true == i) & correctly_classified
            if cls_mask.sum() > 0:
                cls_fooled = (preds_adv[cls_mask] != y_true[cls_mask])
                result.per_class_asr[cls_name] = float(cls_fooled.mean())
            else:
                result.per_class_asr[cls_name] = 0.0

        # Confidence analysis
        correct_probs_clean = probs_clean[np.arange(len(y_true)), preds_clean]
        correct_probs_adv = probs_adv[np.arange(len(y_true)), preds_adv]
        result.mean_confidence_clean = float(correct_probs_clean.mean())
        result.mean_confidence_adv = float(correct_probs_adv.mean())
        result.confidence_drop = result.mean_confidence_clean - result.mean_confidence_adv

        return result

    def epsilon_sweep(
        self,
        attack_fn: callable,
        X: np.ndarray,
        y: np.ndarray,
        epsilons: Optional[List[float]] = None,
    ) -> Dict[float, AttackResult]:
        """
        Evaluate attack success rate across a range of epsilon values.

        Parameters
        ----------
        attack_fn : callable(X, y, epsilon) -> X_adv
        epsilons  : list of epsilon values to sweep

        Returns
        -------
        dict: epsilon -> AttackResult
        """
        if epsilons is None:
            epsilons = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]

        sweep_results = {}
        for eps in epsilons:
            logger.info(f"  epsilon={eps:.3f}...")
            X_adv = attack_fn(X, y, eps)
            result = self.evaluate_attack(f"eps={eps:.3f}", X, X_adv, y)
            sweep_results[eps] = result

        return sweep_results

    def compare_attacks(self, results: List[AttackResult]) -> str:
        """Generate a comparison table across multiple attacks."""
        header = (
            f"\n{'Attack':<12} {'ASR':>8} {'Evasion':>8} {'Adv Acc':>8} "
            f"{'L2':>8} {'Linf':>8} {'Conf Drop':>10}"
        )
        separator = "-" * len(header)
        rows = [header, separator]

        for r in results:
            rows.append(
                f"{r.attack_name:<12} "
                f"{r.attack_success_rate:>8.4f} "
                f"{r.detection_evasion_rate:>8.4f} "
                f"{r.adversarial_accuracy:>8.4f} "
                f"{r.perturbation.l2_mean:>8.4f} "
                f"{r.perturbation.linf_mean:>8.4f} "
                f"{r.confidence_drop:>10.4f}"
            )

        return "\n".join(rows)

    def transferability_test(
        self,
        source_model: nn.Module,
        target_model: nn.Module,
        attack_fn: callable,
        X: np.ndarray,
        y: np.ndarray,
        attack_name: str = "transferred",
    ) -> Dict[str, AttackResult]:
        """
        Test if adversarial examples crafted for source_model transfer to target_model.

        Returns
        -------
        dict with keys 'source' and 'target'
        """
        self.model = source_model
        self.model.to(self.device)
        self.model.eval()
        X_adv = attack_fn(X, y)
        source_result = self.evaluate_attack(f"{attack_name}_source", X, X_adv, y)

        self.model = target_model
        self.model.to(self.device)
        self.model.eval()
        target_result = self.evaluate_attack(f"{attack_name}_transfer", X, X_adv, y)

        logger.info(f"Transferability: source ASR={source_result.attack_success_rate:.3f}, "
                    f"target ASR={target_result.attack_success_rate:.3f}")
        return {"source": source_result, "target": target_result}

    def save_results(self, results: List[AttackResult], output_dir: str) -> None:
        """Save evaluation results to JSON."""
        os.makedirs(output_dir, exist_ok=True)
        output = {r.attack_name: r.to_dict() for r in results}
        path = os.path.join(output_dir, "robustness_results.json")
        with open(path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Results saved to {path}")

    def plot_epsilon_sweep(
        self,
        sweep_results: Dict[float, AttackResult],
        attack_name: str,
        output_dir: str,
    ) -> None:
        """Plot ASR and evasion rate vs epsilon."""
        if not HAS_MATPLOTLIB:
            logger.warning("matplotlib not available; skipping plot")
            return

        epsilons = sorted(sweep_results.keys())
        asrs = [sweep_results[e].attack_success_rate for e in epsilons]
        evasions = [sweep_results[e].detection_evasion_rate for e in epsilons]
        l2s = [sweep_results[e].perturbation.l2_mean for e in epsilons]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f"Epsilon Sweep: {attack_name.upper()}", fontsize=14)

        axes[0].plot(epsilons, asrs, "b-o", linewidth=2)
        axes[0].set_xlabel("Epsilon")
        axes[0].set_ylabel("Attack Success Rate")
        axes[0].set_title("ASR vs Epsilon")
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(0, 1)

        axes[1].plot(epsilons, evasions, "r-s", linewidth=2)
        axes[1].set_xlabel("Epsilon")
        axes[1].set_ylabel("Detection Evasion Rate")
        axes[1].set_title("Evasion Rate vs Epsilon")
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim(0, 1)

        axes[2].plot(epsilons, l2s, "g-^", linewidth=2)
        axes[2].set_xlabel("Epsilon")
        axes[2].set_ylabel("Mean L2 Perturbation")
        axes[2].set_title("Perturbation Magnitude vs Epsilon")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"epsilon_sweep_{attack_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Plot saved to {path}")

    def plot_comparison_radar(
        self, results: List[AttackResult], output_dir: str
    ) -> None:
        """Spider/radar plot comparing attacks across multiple dimensions."""
        if not HAS_MATPLOTLIB:
            return

        metrics = ["ASR", "Evasion", "L2 (norm)", "Linf (norm)", "Conf Drop"]
        n_metrics = len(metrics)
        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

        for r, color in zip(results, colors):
            # Normalise values to [0,1] for radar
            values = [
                r.attack_success_rate,
                r.detection_evasion_rate,
                min(r.perturbation.l2_mean / 5.0, 1.0),
                min(r.perturbation.linf_mean / 1.0, 1.0),
                min(r.confidence_drop, 1.0),
            ]
            values += values[:1]
            ax.plot(angles, values, "o-", linewidth=2, label=r.attack_name, color=color)
            ax.fill(angles, values, alpha=0.1, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, size=11)
        ax.set_ylim(0, 1)
        ax.set_title("Attack Comparison (Radar)", size=14, pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "attack_comparison_radar.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Radar plot saved to {path}")


# ==============================================================
# CLI entry point
# ==============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate IDS robustness against adversarial attacks")
    parser.add_argument("--model-dir", type=str, default="saved_models",
                        help="Directory containing ids_model.pt and ids_loader.joblib")
    parser.add_argument("--data", type=str, default="data/sample_nsl_kdd.csv")
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--attacks", nargs="+", default=["fgsm", "pgd", "cw", "zoo"],
                        help="Which attacks to evaluate")
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--n-samples", type=int, default=500,
                        help="Max number of test samples to evaluate (for speed)")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--epsilon-sweep", action="store_true",
                        help="Run epsilon sweep for each attack")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load model
    from train_ids_model import load_trained_model
    model, meta = load_trained_model(args.model_dir, device=torch.device(args.device))
    loader_obj = meta["loader"]
    class_names = meta["checkpoint"]["class_names"]
    logger.info(f"Loaded model. Classes: {class_names}")

    # Load and preprocess data
    from nsl_kdd_loader import load_nsl_kdd
    data = load_nsl_kdd(
        train_path=args.data,
        binary=loader_obj.binary_classification,
        scaler=loader_obj.scaler_type,
        has_header=not args.no_header,
    )
    X_test = data["X_test"][:args.n_samples]
    y_test = data["y_test"][:args.n_samples]
    logger.info(f"Evaluating on {len(X_test)} samples")

    # Set up evaluator
    evaluator = RobustnessEvaluator(
        model=model,
        class_names=class_names,
        device=args.device,
    )

    # Import attack utilities
    from adversarial_attacks import create_attack, AttackConfig

    all_results = []
    for attack_name in args.attacks:
        logger.info(f"\nRunning {attack_name.upper()}...")
        atk = create_attack(
            attack_name, model, epsilon=args.epsilon, device=args.device
        )
        X_adv = atk.attack(X_test, y_test)
        result = evaluator.evaluate_attack(attack_name, X_test, X_adv, y_test)
        all_results.append(result)
        print(result.summary())

        if args.epsilon_sweep:
            def attack_with_eps(X, y, eps):
                a = create_attack(attack_name, model, epsilon=eps, device=args.device)
                return a.attack(X, y)
            sweep = evaluator.epsilon_sweep(attack_with_eps, X_test, y_test)
            evaluator.plot_epsilon_sweep(sweep, attack_name, args.output_dir)

    # Comparison table
    print("\n" + evaluator.compare_attacks(all_results))

    # Save
    evaluator.save_results(all_results, args.output_dir)
    if len(all_results) > 1:
        evaluator.plot_comparison_radar(all_results, args.output_dir)


if __name__ == "__main__":
    main()
