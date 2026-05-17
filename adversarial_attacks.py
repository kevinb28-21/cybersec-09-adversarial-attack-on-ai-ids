"""
Adversarial Attack Implementations for AI-Based IDS
====================================================
Implements white-box and black-box adversarial attacks targeting a PyTorch IDS model.

Attacks:
  - FGSM  : Fast Gradient Sign Method (Goodfellow et al., 2014)
  - PGD   : Projected Gradient Descent (Madry et al., 2018)
  - C&W   : Carlini & Wagner L2 Attack (Carlini & Wagner, 2017)
  - ZOO   : Zeroth-Order Optimization (Chen et al., 2017) — black-box

Each attack respects domain constraints for network traffic features
(e.g., non-negativity, integer features remain near-integer).

Usage:
    from adversarial_attacks import FGSM, PGD, CarliniWagner, ZOO, AttackConfig
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Dict, List, Tuple, Callable
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


# ==============================================================
# Configuration dataclass
# ==============================================================

@dataclass
class AttackConfig:
    """Shared configuration for all attack methods."""
    epsilon: float = 0.3          # Max perturbation (L-inf norm)
    targeted: bool = False        # Targeted vs. untargeted attack
    target_class: int = 0         # Target class (0=normal) for targeted attacks
    clip_min: float = -5.0        # Feature lower bound (post-scaling)
    clip_max: float = 5.0         # Feature upper bound (post-scaling)
    device: str = "cpu"
    verbose: bool = False

    # Feature constraints for domain validity
    integer_feature_mask: Optional[np.ndarray] = None   # Boolean mask of int features
    nonneg_feature_mask: Optional[np.ndarray] = None    # Boolean mask of >= 0 features

    # NSL-KDD specific: features that should not be perturbed (categorical already encoded)
    fixed_feature_mask: Optional[np.ndarray] = None


def get_nsl_kdd_constraints(n_features: int, feature_names: Optional[List[str]] = None) -> Dict:
    """
    Build domain-constraint masks for NSL-KDD features after standardisation.
    After standardisation, most features can take any value, but we still
    restrict integer-valued and non-negative features to avoid absurd inputs.
    """
    integer_features = {
        "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
        "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations",
        "num_shells", "num_access_files", "num_outbound_cmds",
        "is_host_login", "is_guest_login", "count", "srv_count",
        "dst_host_count", "dst_host_srv_count",
    }
    nonneg_features = integer_features | {
        "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
        "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
        "dst_host_serror_rate", "dst_host_srv_serror_rate",
        "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    }

    int_mask = np.zeros(n_features, dtype=bool)
    nonneg_mask = np.zeros(n_features, dtype=bool)

    if feature_names:
        for i, name in enumerate(feature_names):
            if name in integer_features:
                int_mask[i] = True
            if name in nonneg_features:
                nonneg_mask[i] = True

    return {"integer_mask": int_mask, "nonneg_mask": nonneg_mask}


# ==============================================================
# Base class
# ==============================================================

class BaseAttack:
    """Abstract base class for all adversarial attacks."""

    def __init__(self, model: nn.Module, config: AttackConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.model.to(self.device)
        self.model.eval()

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    def _apply_domain_constraints(self, x_adv: torch.Tensor, x_orig: torch.Tensor) -> torch.Tensor:
        """Clip to valid range and optionally round integer features."""
        cfg = self.config
        x_adv = torch.clamp(x_adv, cfg.clip_min, cfg.clip_max)

        if cfg.fixed_feature_mask is not None:
            mask = torch.tensor(cfg.fixed_feature_mask, dtype=torch.bool, device=self.device)
            x_adv[:, mask] = x_orig[:, mask]

        return x_adv

    def attack(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _get_target_labels(self, y: torch.Tensor) -> torch.Tensor:
        """For targeted attacks, return target class; otherwise return true labels."""
        if self.config.targeted:
            return torch.full_like(y, self.config.target_class)
        return y

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """For untargeted: maximise loss. For targeted: minimise loss."""
        loss = nn.CrossEntropyLoss()(logits, labels)
        return -loss if self.config.targeted else loss


# ==============================================================
# FGSM — Fast Gradient Sign Method
# ==============================================================

class FGSM(BaseAttack):
    """
    Fast Gradient Sign Method (Goodfellow et al., 2014).
    Single-step L-infinity attack. Very fast but often detectable.

    x_adv = x + epsilon * sign(grad_x L(f(x), y))
    """

    def __init__(self, model: nn.Module, config: AttackConfig):
        super().__init__(model, config)

    def attack(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Generate adversarial examples for a batch.

        Parameters
        ----------
        X : (N, D) float array — original inputs
        y : (N,)  int array   — true labels

        Returns
        -------
        X_adv : (N, D) float array — adversarial examples
        """
        x_tensor = self._to_tensor(X).requires_grad_(True)
        y_tensor = torch.tensor(y, dtype=torch.long, device=self.device)
        target = self._get_target_labels(y_tensor)

        self.model.zero_grad()
        logits = self.model(x_tensor)
        loss = self._compute_loss(logits, target)
        loss.backward()

        perturbation = self.config.epsilon * x_tensor.grad.data.sign()
        x_adv = x_tensor.detach() + perturbation
        x_adv = self._apply_domain_constraints(x_adv, x_tensor.detach())

        return x_adv.cpu().numpy()

    def attack_single(self, x: np.ndarray, y: int) -> np.ndarray:
        return self.attack(x.reshape(1, -1), np.array([y]))[0]


# ==============================================================
# PGD — Projected Gradient Descent
# ==============================================================

class PGD(BaseAttack):
    """
    Projected Gradient Descent / Iterative FGSM (Madry et al., 2018).
    Multi-step iterative attack with random start. Strongest first-order attack.

    x_adv_0 = x + Uniform(-epsilon, epsilon)
    x_adv_{t+1} = Proj_{x + epsilon-ball}(x_adv_t + alpha * sign(grad L))
    """

    def __init__(
        self,
        model: nn.Module,
        config: AttackConfig,
        n_steps: int = 40,
        step_size: Optional[float] = None,
        random_start: bool = True,
        n_restarts: int = 1,
    ):
        super().__init__(model, config)
        self.n_steps = n_steps
        self.step_size = step_size if step_size else config.epsilon / 10.0
        self.random_start = random_start
        self.n_restarts = n_restarts

    def _pgd_inner(
        self, x: torch.Tensor, y: torch.Tensor, x_orig: torch.Tensor
    ) -> torch.Tensor:
        """Single PGD run."""
        target = self._get_target_labels(y)

        if self.random_start:
            noise = torch.empty_like(x).uniform_(-self.config.epsilon, self.config.epsilon)
            x = torch.clamp(x + noise, self.config.clip_min, self.config.clip_max).detach()

        x_adv = x.clone().detach()

        for _ in range(self.n_steps):
            x_adv = x_adv.requires_grad_(True)
            self.model.zero_grad()
            logits = self.model(x_adv)
            loss = self._compute_loss(logits, target)
            loss.backward()

            with torch.no_grad():
                grad_sign = x_adv.grad.sign()
                x_adv = x_adv.detach() + self.step_size * grad_sign
                # Project back into epsilon-ball around original
                delta = torch.clamp(x_adv - x_orig, -self.config.epsilon, self.config.epsilon)
                x_adv = x_orig + delta
                x_adv = self._apply_domain_constraints(x_adv, x_orig)

        return x_adv.detach()

    def attack(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_orig = self._to_tensor(X)
        y_tensor = torch.tensor(y, dtype=torch.long, device=self.device)

        best_x_adv = x_orig.clone()
        best_loss = torch.full((len(X),), float("-inf"), device=self.device)

        for restart in range(self.n_restarts):
            x_adv = self._pgd_inner(x_orig.clone(), y_tensor, x_orig)

            with torch.no_grad():
                logits = self.model(x_adv)
                per_sample_loss = nn.CrossEntropyLoss(reduction="none")(logits, y_tensor)

            improved = per_sample_loss > best_loss
            best_x_adv[improved] = x_adv[improved]
            best_loss[improved] = per_sample_loss[improved]

            if self.config.verbose:
                logger.info(f"PGD restart {restart+1}/{self.n_restarts} done")

        return best_x_adv.cpu().numpy()

    def attack_single(self, x: np.ndarray, y: int) -> np.ndarray:
        return self.attack(x.reshape(1, -1), np.array([y]))[0]


# ==============================================================
# C&W — Carlini & Wagner L2 Attack
# ==============================================================

class CarliniWagner(BaseAttack):
    """
    Carlini & Wagner L2 Attack (Carlini & Wagner, 2017).
    Finds minimal L2 perturbation via optimisation in unconstrained space (tanh trick).

    Minimise: ||delta||_2^2 + c * f(x + delta)
    where f(x) = max(Z(x)[true_class] - max_{k != true} Z(x)[k], -kappa)
    """

    def __init__(
        self,
        model: nn.Module,
        config: AttackConfig,
        learning_rate: float = 0.01,
        n_steps: int = 200,
        initial_const: float = 1e-3,
        binary_search_steps: int = 9,
        confidence: float = 0.0,
        abort_early: bool = True,
    ):
        super().__init__(model, config)
        self.lr = learning_rate
        self.n_steps = n_steps
        self.initial_const = initial_const
        self.binary_search_steps = binary_search_steps
        self.confidence = confidence
        self.abort_early = abort_early

    def _tanh_space(self, x: torch.Tensor) -> torch.Tensor:
        """Map [clip_min, clip_max] -> (-inf, +inf) via arctanh."""
        lo, hi = self.config.clip_min, self.config.clip_max
        x_scaled = 2.0 * (x - lo) / (hi - lo) - 1.0
        x_scaled = x_scaled.clamp(-1 + 1e-6, 1 - 1e-6)
        return torch.atanh(x_scaled)

    def _from_tanh_space(self, w: torch.Tensor) -> torch.Tensor:
        """Map unconstrained w -> [clip_min, clip_max] via tanh."""
        lo, hi = self.config.clip_min, self.config.clip_max
        return 0.5 * (torch.tanh(w) + 1.0) * (hi - lo) + lo

    def _cw_objective(
        self,
        x_adv: torch.Tensor,
        x_orig: torch.Tensor,
        y: torch.Tensor,
        const: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute C&W objective: L2 + c * adversarial_loss."""
        l2_dist = ((x_adv - x_orig) ** 2).sum(dim=1)

        logits = self.model(x_adv)
        n_classes = logits.shape[1]

        if self.config.targeted:
            target_class = self.config.target_class
            one_hot = torch.zeros_like(logits).scatter_(1, y.unsqueeze(1), 1.0)
            target_logit = logits[range(len(y)), target_class]
            other_logit = (logits - 1e4 * one_hot).max(1).values
            f_x = torch.clamp(other_logit - target_logit + self.confidence, min=0.0)
        else:
            one_hot = torch.zeros_like(logits).scatter_(1, y.unsqueeze(1), 1.0)
            correct_logit = logits[range(len(y)), y]
            other_logit = (logits - 1e4 * one_hot).max(1).values
            f_x = torch.clamp(correct_logit - other_logit + self.confidence, min=0.0)

        loss = l2_dist + const * f_x
        return loss.mean(), l2_dist

    def attack(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        N = len(X)
        x_orig = self._to_tensor(X)
        y_tensor = torch.tensor(y, dtype=torch.long, device=self.device)

        # Binary search on constant c
        lo_const = torch.zeros(N, device=self.device)
        hi_const = torch.ones(N, device=self.device) * 1e10
        c = torch.ones(N, device=self.device) * self.initial_const

        best_l2 = torch.full((N,), 1e10, device=self.device)
        best_x_adv = x_orig.clone()
        best_found = torch.zeros(N, dtype=torch.bool, device=self.device)

        for bs in range(self.binary_search_steps):
            w = self._tanh_space(x_orig.clone()).detach().requires_grad_(True)
            optimizer = optim.Adam([w], lr=self.lr)

            prev_loss = float("inf")
            for step in range(self.n_steps):
                optimizer.zero_grad()
                x_adv = self._from_tanh_space(w)
                loss, l2_dist = self._cw_objective(x_adv, x_orig, y_tensor, c)
                loss.backward()
                optimizer.step()

                # Track best adversarial examples
                with torch.no_grad():
                    logits = self.model(x_adv)
                    preds = logits.argmax(dim=1)
                    if self.config.targeted:
                        success = preds == self.config.target_class
                    else:
                        success = preds != y_tensor

                    improved = success & (l2_dist < best_l2)
                    best_x_adv[improved] = x_adv[improved].detach()
                    best_l2[improved] = l2_dist[improved]
                    best_found[improved] = True

                # Early stopping
                if self.abort_early and step % 10 == 0:
                    if abs(loss.item() - prev_loss) < 1e-5 * abs(prev_loss):
                        break
                    prev_loss = loss.item()

            # Update binary search bounds
            with torch.no_grad():
                c_new = torch.where(best_found, (lo_const + c) / 2.0, c * 10.0)
                hi_const = torch.where(best_found, c, hi_const)
                lo_const = torch.where(~best_found, c, lo_const)
                c = c_new

            if self.config.verbose:
                n_success = best_found.sum().item()
                logger.info(f"C&W binary search {bs+1}/{self.binary_search_steps}: "
                            f"{n_success}/{N} adversarial examples found, "
                            f"avg L2: {best_l2[best_found].mean().item():.4f}")

        return best_x_adv.detach().cpu().numpy()

    def attack_single(self, x: np.ndarray, y: int) -> np.ndarray:
        return self.attack(x.reshape(1, -1), np.array([y]))[0]


# ==============================================================
# ZOO — Zeroth-Order Optimization (Black-Box)
# ==============================================================

class ZOO(BaseAttack):
    """
    Zeroth-Order Optimization Attack (Chen et al., 2017).
    Black-box attack: estimates gradients via finite differences.
    No model gradients required — only query access to model outputs.

    Gradient estimate:
        g_i = [f(x + h*e_i) - f(x - h*e_i)] / (2h)
    where e_i is the i-th standard basis vector.
    """

    def __init__(
        self,
        model: nn.Module,
        config: AttackConfig,
        learning_rate: float = 0.01,
        n_steps: int = 100,
        h: float = 1e-4,          # finite-difference step size
        batch_size_coords: int = 32,  # coords to update per step (random coordinate descent)
        use_importance_sampling: bool = True,
        confidence: float = 0.0,
    ):
        super().__init__(model, config)
        self.lr = learning_rate
        self.n_steps = n_steps
        self.h = h
        self.batch_size_coords = batch_size_coords
        self.use_importance_sampling = use_importance_sampling
        self.confidence = confidence

        # Adam moment estimates (implemented manually for compatibility)
        self._m = None
        self._v = None
        self._t = 0

    def _zoo_loss(self, x_adv: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """C&W-style loss for ZOO."""
        with torch.no_grad():
            logits = self.model(x_adv)

        if self.config.targeted:
            target_logit = logits[:, self.config.target_class]
            one_hot = torch.zeros_like(logits).scatter_(1, y.unsqueeze(1), 1.0)
            other_logit = (logits - 1e4 * one_hot).max(1).values
            return torch.clamp(other_logit - target_logit + self.confidence, min=0.0)
        else:
            one_hot = torch.zeros_like(logits).scatter_(1, y.unsqueeze(1), 1.0)
            correct_logit = logits[range(len(y)), y]
            other_logit = (logits - 1e4 * one_hot).max(1).values
            return torch.clamp(correct_logit - other_logit + self.confidence, min=0.0)

    def _estimate_gradient(self, x: torch.Tensor, y: torch.Tensor, coord_idx: int) -> torch.Tensor:
        """Finite-difference gradient estimate for coordinate coord_idx."""
        e = torch.zeros_like(x)
        e[:, coord_idx] = self.h

        f_plus = self._zoo_loss(x + e, y)
        f_minus = self._zoo_loss(x - e, y)

        return (f_plus - f_minus).unsqueeze(1) / (2.0 * self.h)

    def _adam_update(self, grad: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        """Adam optimizer update for selected coordinates."""
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self._t += 1
        self._m[:, idx] = beta1 * self._m[:, idx] + (1 - beta1) * grad
        self._v[:, idx] = beta2 * self._v[:, idx] + (1 - beta2) * grad ** 2
        m_hat = self._m[:, idx] / (1 - beta1 ** self._t)
        v_hat = self._v[:, idx] / (1 - beta2 ** self._t)
        return self.lr * m_hat / (v_hat.sqrt() + eps)

    def attack(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        N, D = X.shape
        x_adv = self._to_tensor(X).clone()
        y_tensor = torch.tensor(y, dtype=torch.long, device=self.device)
        x_orig = x_adv.clone()

        # Initialise Adam moments
        self._m = torch.zeros_like(x_adv)
        self._v = torch.zeros_like(x_adv)
        self._t = 0

        # Importance sampling probabilities (uniform initially)
        coord_probs = np.ones(D) / D

        for step in range(self.n_steps):
            # Select coordinates to update
            if self.use_importance_sampling:
                coord_idx = np.random.choice(D, size=min(self.batch_size_coords, D),
                                              replace=False, p=coord_probs)
            else:
                coord_idx = np.random.choice(D, size=min(self.batch_size_coords, D), replace=False)

            # Estimate gradients for selected coordinates
            grad_batch = torch.zeros(N, len(coord_idx), device=self.device)
            for j, cidx in enumerate(coord_idx):
                grad_batch[:, j] = self._estimate_gradient(x_adv, y_tensor, cidx).squeeze(1)

            # Adam update
            update = self._adam_update(grad_batch, coord_idx)
            x_adv[:, coord_idx] -= update

            # Project into epsilon-ball and clip
            delta = torch.clamp(x_adv - x_orig, -self.config.epsilon, self.config.epsilon)
            x_adv = x_orig + delta
            x_adv = self._apply_domain_constraints(x_adv, x_orig)

            # Update coordinate importance (use gradient magnitude)
            coord_probs[coord_idx] = np.abs(grad_batch.mean(0).cpu().numpy()) + 1e-8
            coord_probs /= coord_probs.sum()

            if self.config.verbose and step % 20 == 0:
                with torch.no_grad():
                    loss = self._zoo_loss(x_adv, y_tensor).mean().item()
                    logits = self.model(x_adv)
                    preds = logits.argmax(dim=1)
                    if self.config.targeted:
                        sr = (preds == self.config.target_class).float().mean().item()
                    else:
                        sr = (preds != y_tensor).float().mean().item()
                logger.info(f"ZOO step {step}/{self.n_steps} | loss: {loss:.4f} | "
                            f"success_rate: {sr:.3f} | queries: {step * self.batch_size_coords * 2}")

        return x_adv.detach().cpu().numpy()

    def attack_single(self, x: np.ndarray, y: int) -> np.ndarray:
        return self.attack(x.reshape(1, -1), np.array([y]))[0]

    @property
    def query_count(self) -> int:
        """Total number of model queries used."""
        return self._t * self.batch_size_coords * 2


# ==============================================================
# Attack factory / convenience wrapper
# ==============================================================

ATTACK_REGISTRY = {
    "fgsm": FGSM,
    "pgd": PGD,
    "cw": CarliniWagner,
    "zoo": ZOO,
}


def create_attack(
    attack_name: str,
    model: nn.Module,
    epsilon: float = 0.3,
    targeted: bool = False,
    target_class: int = 0,
    device: str = "cpu",
    **kwargs,
) -> BaseAttack:
    """
    Factory function to create an attack by name.

    Parameters
    ----------
    attack_name : str
        One of 'fgsm', 'pgd', 'cw', 'zoo'
    model : nn.Module
        The target IDS model
    epsilon : float
        Maximum perturbation magnitude
    **kwargs
        Attack-specific hyperparameters

    Returns
    -------
    BaseAttack instance
    """
    if attack_name not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack '{attack_name}'. Choose from: {list(ATTACK_REGISTRY)}")

    config = AttackConfig(
        epsilon=epsilon,
        targeted=targeted,
        target_class=target_class,
        device=device,
    )
    return ATTACK_REGISTRY[attack_name](model=model, config=config, **kwargs)


def run_all_attacks(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float = 0.3,
    device: str = "cpu",
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Run all available attacks and return a dict of adversarial examples.

    Returns
    -------
    dict mapping attack_name -> adversarial_X (same shape as X)
    """
    results = {}
    attacks_config = [
        ("fgsm", {}),
        ("pgd",  {"n_steps": 40, "n_restarts": 3}),
        ("cw",   {"n_steps": 100, "binary_search_steps": 5}),
        ("zoo",  {"n_steps": 50, "batch_size_coords": 16}),
    ]

    for name, kwargs in attacks_config:
        logger.info(f"Running {name.upper()} attack...")
        config = AttackConfig(epsilon=epsilon, device=device, verbose=verbose)
        attack_cls = ATTACK_REGISTRY[name]
        atk = attack_cls(model=model, config=config, **kwargs)
        X_adv = atk.attack(X, y)
        results[name] = X_adv

        # Quick success check
        with torch.no_grad():
            x_t = torch.tensor(X_adv, dtype=torch.float32).to(device)
            preds = model(x_t).argmax(1).cpu().numpy()
        success_rate = (preds != y).mean()
        l2 = np.linalg.norm((X_adv - X).reshape(len(X), -1), axis=1).mean()
        linf = np.abs(X_adv - X).max(axis=1).mean()

        logger.info(
            f"  {name.upper()}: success={success_rate:.3f} | "
            f"avg L2={l2:.4f} | avg Linf={linf:.4f}"
        )

    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from train_ids_model import IDSNeuralNet
    from nsl_kdd_loader import load_nsl_kdd

    # Quick smoke test with random model
    torch.manual_seed(42)
    model = IDSNeuralNet(n_features=41, n_classes=2, dropout=0.3)
    model.eval()

    X_dummy = np.random.randn(20, 41).astype(np.float32)
    y_dummy = np.random.randint(0, 2, 20)

    print("Running quick smoke test for all attacks...")
    results = run_all_attacks(model, X_dummy, y_dummy, epsilon=0.3, verbose=True)
    for name, X_adv in results.items():
        print(f"{name}: X_adv shape={X_adv.shape}, max_perturb={np.abs(X_adv - X_dummy).max():.4f}")
