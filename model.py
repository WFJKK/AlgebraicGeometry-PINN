"""Neural network model and all loss functions."""

import torch
import torch.nn as nn
import numpy as np


class PeriodPINN(nn.Module):
    """
    Physics-Informed Neural Network for computing periods of elliptic curves.

    The network maps λ → (ω₁_real, ω₁_imag, ω₂_real, ω₂_imag).

    Args:
        layers: List of layer sizes, e.g., [1, 64, 64, 64, 4].
        activation: Activation function name.
    """

    def __init__(self, layers, activation="tanh"):
        super(PeriodPINN, self).__init__()

        self.layer_sizes = layers
        self.activation_name = activation

        self.network = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.network.append(nn.Linear(layers[i], layers[i + 1]))

        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, lam):
        """
        Forward pass through the network.

        Args:
            lam: Input tensor of shape (batch_size, 1).

        Returns:
            Tuple of four tensors (omega1_real, omega1_imag, omega2_real, omega2_imag).
        """
        x = lam

        for i in range(len(self.network) - 1):
            x = self.network[i](x)
            x = self.activation(x)

        x = self.network[-1](x)

        omega1_real = x[:, 0:1]
        omega1_imag = x[:, 1:2]
        omega2_real = x[:, 2:3]
        omega2_imag = x[:, 3:4]

        return omega1_real, omega1_imag, omega2_real, omega2_imag


def picard_fuchs_loss(model, lam):
    """
    Compute PDE residual for the Picard-Fuchs equation.

    The equation is:
        λ(1-λ) d²ω₁/dλ² + (1-2λ) dω₁/dλ - (1/4)ω₁ = 0

    Args:
        model: The neural network model.
        lam: Collocation points with requires_grad=True.

    Returns:
        Mean squared PDE residual.
    """
    omega1_real, omega1_imag, omega2_real, omega2_imag = model(lam)

    omega1 = omega1_real

    domega1_dlam = torch.autograd.grad(
        outputs=omega1,
        inputs=lam,
        grad_outputs=torch.ones_like(omega1),
        create_graph=True,
        retain_graph=True,
    )[0]

    d2omega1_dlam2 = torch.autograd.grad(
        outputs=domega1_dlam,
        inputs=lam,
        grad_outputs=torch.ones_like(domega1_dlam),
        create_graph=True,
        retain_graph=True,
    )[0]

    residual = (
        lam * (1 - lam) * d2omega1_dlam2 + (1 - 2 * lam) * domega1_dlam - 0.25 * omega1
    )

    loss = torch.mean(residual**2)

    return loss


def holomorphy_loss(model, lambda_near_zero, taylor_coeffs, device):
    """
    Enforce holomorphy via Taylor series matching near λ=0.

    The solution should have the form:
        ω₁(λ) = a₀ + a₁λ + a₂λ² + ...

    We enforce the first three coefficients match the analytical values.

    Args:
        model: The neural network model.
        lambda_near_zero: Small λ value for evaluation.
        taylor_coeffs: Dictionary with Taylor coefficient targets.
        device: Device for computation.

    Returns:
        Combined loss for Taylor coefficient matching.
    """
    lam = torch.tensor(
        [[lambda_near_zero]], device=device, dtype=torch.float32, requires_grad=True
    )

    omega1_real, omega1_imag, _, _ = model(lam)

    domega1_dlam = torch.autograd.grad(
        outputs=omega1_real,
        inputs=lam,
        grad_outputs=torch.ones_like(omega1_real),
        create_graph=True,
        retain_graph=True,
    )[0]

    d2omega1_dlam2 = torch.autograd.grad(
        outputs=domega1_dlam,
        inputs=lam,
        grad_outputs=torch.ones_like(domega1_dlam),
        create_graph=True,
        retain_graph=True,
    )[0]

    a0_pred = omega1_real.squeeze()
    a1_pred = domega1_dlam.squeeze()
    a2_pred = d2omega1_dlam2.squeeze()

    a0_target = taylor_coeffs["taylor_coeff_0"]
    a1_target = taylor_coeffs["taylor_coeff_1"]
    a2_target = taylor_coeffs["taylor_coeff_2"] * 2

    loss_a0 = (a0_pred - a0_target) ** 2
    loss_a1 = (a1_pred - a1_target) ** 2
    loss_a2 = (a2_pred - a2_target) ** 2

    loss_imag = omega1_imag.squeeze() ** 2

    total_loss = loss_a0 + loss_a1 + loss_a2 + loss_imag

    return total_loss


def normalization_loss(model, lambda_near_zero, device):
    """
    Enforce normalization ω₁(0) = π.

    Since we can't evaluate exactly at λ=0, we evaluate at small λ
    and enforce the magnitude ≈ π.

    Args:
        model: The neural network model.
        lambda_near_zero: Small λ value for evaluation.
        device: Device for computation.

    Returns:
        Loss for normalization constraint.
    """
    lam = torch.tensor([[lambda_near_zero]], device=device, dtype=torch.float32)

    omega1_real, omega1_imag, _, _ = model(lam)

    omega1_mag = torch.sqrt(omega1_real**2 + omega1_imag**2)

    loss = (omega1_mag - np.pi) ** 2

    return loss.squeeze()