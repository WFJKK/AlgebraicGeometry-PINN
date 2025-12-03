"""Data utilities for generating collocation points."""

import torch


def generate_collocation_points(num_points, lambda_min, lambda_max, device=None):
    """
    Generate random collocation points for training.

    Args:
        num_points: Number of collocation points to generate.
        lambda_min: Minimum value of λ.
        lambda_max: Maximum value of λ.
        device: Device to create tensors on.

    Returns:
        Tensor of shape (num_points, 1) with requires_grad=True.
    """
    if device is None:
        device = torch.device("cpu")

    lam = lambda_min + (lambda_max - lambda_min) * torch.rand(
        num_points, 1, device=device, dtype=torch.float32
    )

    lam.requires_grad = True

    return lam
