"""Configuration for PINN training with holomorphy constraints."""

import torch
import numpy as np


def get_device():
    """Detect and return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA - {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")
    return device


DEVICE = get_device()

MODEL_CONFIG = {
    "layers": [1, 64, 64, 64, 64, 4],
    "activation": "tanh",
}

TRAINING_CONFIG = {
    "num_epochs": 10000,
    "learning_rate": 1e-3,
    "num_collocation": 2000,
    "lambda_min": 0.1,
    "lambda_max": 0.9,
    "print_every": 500,
    "validate_every": 500,
    "num_validation": 2000,
}

LOSS_WEIGHTS = {
    "pde_weight": 1.0,
    "holomorphy_weight": 100.0,
    "normalization_weight": 50.0,
}

HOLOMORPHY_CONFIG = {
    "lambda_near_zero": 0.001,
    "taylor_coeff_0": np.pi,
    "taylor_coeff_1": np.pi / 4,
    "taylor_coeff_2": 9 * np.pi / 64,
}


def get_config():
    """Return complete configuration as dictionary."""
    return {
        "model": MODEL_CONFIG,
        "training": TRAINING_CONFIG,
        "loss_weights": LOSS_WEIGHTS,
        "holomorphy": HOLOMORPHY_CONFIG,
    }


def print_config():
    """Print configuration in readable format."""
    print("=" * 70)
    print("PINN Configuration")
    print("=" * 70)
    print()

    print("Device:")
    print(f"  {DEVICE}")
    print()

    print("Model Architecture:")
    for key, value in MODEL_CONFIG.items():
        print(f"  {key}: {value}")
    print()

    print("Training Configuration:")
    for key, value in TRAINING_CONFIG.items():
        print(f"  {key}: {value}")
    print()

    print("Loss Weights:")
    for key, value in LOSS_WEIGHTS.items():
        print(f"  {key}: {value}")
    print()

    print("Holomorphy Conditions:")
    print(f"  λ_near_zero: {HOLOMORPHY_CONFIG['lambda_near_zero']}")
    print("  Taylor coefficients:")
    print(f"    a₀ (constant): {HOLOMORPHY_CONFIG['taylor_coeff_0']:.6f}")
    print(f"    a₁ (linear):   {HOLOMORPHY_CONFIG['taylor_coeff_1']:.6f}")
    print(f"    a₂ (quadratic): {HOLOMORPHY_CONFIG['taylor_coeff_2']:.6f}")
    print()
    print("=" * 70)
    print()
