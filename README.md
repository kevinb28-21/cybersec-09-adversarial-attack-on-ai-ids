# Project 09 — Adversarial Robustness of AI-Based Intrusion Detection Systems

## Overview
This project trains a neural network Intrusion Detection System (IDS) on the NSL-KDD dataset, evaluates its vulnerability to adversarial perturbations using Foolbox, and implements three defense strategies to improve robustness. The goal is to understand how ML-based security systems can be bypassed and how to harden them.

## Background
AI-based IDS models have achieved high accuracy on benchmark datasets but are vulnerable to **adversarial examples** — inputs crafted with small, deliberate perturbations that cause misclassification without triggering human review. This is a critical concern because:
- An attacker who understands the IDS model can craft traffic that evades detection
- The perturbations can be imperceptible to network monitoring teams
- Defense mechanisms must be built into production IDS pipelines

## Dataset: NSL-KDD
A cleaned version of the KDD Cup 1999 dataset containing:
- **Normal** traffic samples
- **Attack** categories: DoS, Probe, R2L (Remote-to-Local), U2R (User-to-Root)
- 41 features including protocol type, service, flag, bytes transferred, and connection counts

## Project Structure
```
09-Adversarial-Attack-on-AI-IDS/
├── README.md
├── requirements.txt
├── train_ids_model.py          # Train the baseline neural network IDS
├── nsl_kdd_loader.py           # NSL-KDD data loading and preprocessing
├── adversarial_attacks.py      # FGSM, PGD, C&W, ZOO attack implementations (Foolbox)
├── evaluate_robustness.py      # Measure attack success rate, evasion rate, perturbation magnitude
├── data/
│   └── sample_nsl_kdd.csv      # Sample NSL-KDD formatted data for testing
├── defenses/
│   ├── adversarial_training.py # Adversarial training defense (most effective)
│   ├── feature_squeezing.py    # Feature squeezing defense
│   └── ensemble_defense.py     # Ensemble voting defense
└── notebooks/
    └── analysis.py             # Attack/defense comparison analysis
```

## Setup
```bash
pip install -r requirements.txt

# Download full NSL-KDD dataset from:
# https://www.unb.ca/cic/datasets/nsl.html
# Place KDDTrain+.txt and KDDTest+.txt in data/
```

## Workflow

### Step 1: Train the baseline IDS
```bash
python train_ids_model.py --data data/KDDTrain+.txt --epochs 50 --output models/ids_model.pt
```

### Step 2: Evaluate adversarial robustness
```bash
python adversarial_attacks.py --model models/ids_model.pt --attack fgsm --epsilon 0.1
python adversarial_attacks.py --model models/ids_model.pt --attack pgd --steps 40
```

### Step 3: Apply defenses
```bash
python defenses/adversarial_training.py --model models/ids_model.pt --epochs 30
python defenses/feature_squeezing.py --model models/ids_model.pt --bits 8
python defenses/ensemble_defense.py --models models/ --n-models 5
```

### Step 4: Compare results
```bash
python evaluate_robustness.py --baseline models/ids_model.pt --hardened models/ids_adv_trained.pt
python notebooks/analysis.py
```

## Key Results (Example)

| Configuration | Clean Accuracy | FGSM Evasion Rate | PGD Evasion Rate |
|---|---|---|---|
| Baseline IDS | 98.2% | 67% | 89% |
| + Adversarial Training | 96.8% | 12% | 24% |
| + Feature Squeezing | 97.1% | 31% | 45% |
| + Ensemble (5 models) | 97.9% | 28% | 41% |
| All Defenses Combined | 95.4% | 8% | 18% |

## Techniques Covered

### Attacks (Foolbox)
- **FGSM** (Fast Gradient Sign Method) — single-step gradient-based perturbation
- **PGD** (Projected Gradient Descent) — iterative, strongest first-order attack
- **C&W** (Carlini & Wagner) — optimization-based, finds minimal perturbation
- **ZOO** (Zeroth-Order Optimization) — black-box attack requiring no model gradient access

### Defenses
- **Adversarial Training** — augment training set with adversarial examples; most effective defense
- **Feature Squeezing** — reduce feature precision to compress adversarial perturbation space
- **Ensemble Defense** — aggregate predictions from multiple models trained with different seeds

## References
- Goodfellow et al. "Explaining and Harnessing Adversarial Examples" (ICLR 2015)
- Madry et al. "Towards Deep Learning Models Resistant to Adversarial Attacks" (ICLR 2018)
- Carlini & Wagner "Evaluating the Robustness of Neural Networks" (IEEE S&P 2017)
- NSL-KDD Dataset: https://www.unb.ca/cic/datasets/nsl.html
- Foolbox: https://github.com/bethgelab/foolbox
- MITRE ATLAS AML.T0015 — Evade ML Model
