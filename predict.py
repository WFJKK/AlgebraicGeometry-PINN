"""Prediction script for trained PINN model. Automatically compares with the known analytic solution."""

import torch
import argparse
import numpy as np
from scipy.special import hyp2f1
from model import PeriodPINN
from config import DEVICE


def load_model(checkpoint_path="checkpoints/pinn_elliptic_best.pth", device=None):
    """
    Load a trained PINN model from checkpoint.

    Args:
        checkpoint_path: Path to the saved checkpoint.
        device: Device to load model on.

    Returns:
        Tuple of (model, checkpoint).
    """
    if device is None:
        device = DEVICE

    print(f"Loading checkpoint from: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_config = checkpoint["config"]["model"]

    model = PeriodPINN(
        layers=model_config["layers"], activation=model_config["activation"]
    )

    state_dict = checkpoint["model_state_dict"]
    
    if any(key.startswith("layers.") for key in state_dict.keys()):
        print("  Detected old checkpoint format, converting...")
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("layers."):
                new_key = key.replace("layers.", "network.")
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        state_dict = new_state_dict

    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    print("✓ Model loaded successfully")
    print(f"  Architecture: {model_config['layers']}")
    print(f"  Activation: {model_config['activation']}")
    print(f"  Device: {device}")
    print()

    if "best_val_loss" in checkpoint:
        print("Training info:")
        print(
            f"  Best Validation Loss: {checkpoint['best_val_loss']:.6e} (epoch {checkpoint.get('best_epoch', 'N/A')})"
        )
        if "final_val_losses" in checkpoint:
            print(
                f"  Final Val PDE Loss:  {checkpoint['final_val_losses']['pde_loss']:.6e}"
            )
            print(
                f"  Final Val Holo Loss: {checkpoint['final_val_losses'].get('holo_loss', 'N/A')}"
            )
            print(
                f"  Final Val Norm Loss: {checkpoint['final_val_losses'].get('norm_loss', 'N/A')}"
            )
            print(
                f"  Final Val Total Loss: {checkpoint['final_val_losses']['total_loss']:.6e}"
            )
        print()
    elif "final_losses" in checkpoint:
        print("Training info:")
        print(f"  Final PDE Loss: {checkpoint['final_losses']['pde_loss']:.6e}")
        print(f"  Final BC Loss: {checkpoint['final_losses'].get('bc_loss', 'N/A')}")
        print(f"  Final Total Loss: {checkpoint['final_losses']['total_loss']:.6e}")
        print()

    return model, checkpoint


def predict_periods(model, lambda_value, device=None):
    """
    Predict the periods of an elliptic curve for a given λ value.

    Args:
        model: Trained PINN model.
        lambda_value: λ parameter for the elliptic curve.
        device: Device to use for computation.

    Returns:
        Tuple of (omega1, omega2) as complex numbers.
    """
    if device is None:
        device = DEVICE

    lam_tensor = torch.tensor([[lambda_value]], dtype=torch.float32, device=device)

    with torch.no_grad():
        omega1_real, omega1_imag, omega2_real, omega2_imag = model(lam_tensor)

    omega1 = complex(omega1_real.item(), omega1_imag.item())
    omega2 = complex(omega2_real.item(), omega2_imag.item())

    return omega1, omega2


def get_reference_periods(lambda_value):
    """
    Compute reference periods using hypergeometric functions.

    Args:
        lambda_value: λ parameter in (0, 1).

    Returns:
        Tuple of (omega1_ref, omega2_ref) as complex numbers.
    """
    if not (0 < lambda_value < 1):
        return None, None

    omega1_ref = np.pi * hyp2f1(0.5, 0.5, 1.0, lambda_value)
    omega2_ref = np.pi * 1j * hyp2f1(0.5, 0.5, 1.0, 1.0 - lambda_value)

    return omega1_ref, omega2_ref


def format_complex(z):
    """Format complex number for printing."""
    if abs(z.imag) < 1e-10:
        return f"{z.real:.6f}"
    elif abs(z.real) < 1e-10:
        return f"{z.imag:.6f}i"
    else:
        sign = "+" if z.imag >= 0 else "-"
        return f"{z.real:.6f} {sign} {abs(z.imag):.6f}i"


def compute_error(pred, ref):
    """Compute relative error between prediction and reference."""
    if ref == 0:
        return abs(pred)
    return abs(pred - ref) / abs(ref) * 100


def predict_single_lambda(model, lambda_value, show_reference=True, device=None):
    """
    Predict periods for a single λ value and display results.

    Args:
        model: Trained model.
        lambda_value: λ value to predict.
        show_reference: Whether to show reference values and errors.
        device: Device to use.
    """
    print("=" * 70)
    print(f"Elliptic Curve: E_λ with λ = {lambda_value}")
    print("=" * 70)
    print()
    print(f"Legendre form: y² = x(x - 1)(x - {lambda_value})")
    print()

    omega1_pred, omega2_pred = predict_periods(model, lambda_value, device)

    print("PINN Predictions:")
    print(f"  ω₁ = {format_complex(omega1_pred)}")
    print(f"  ω₂ = {format_complex(omega2_pred)}")
    print()

    tau = omega2_pred / omega1_pred
    q = np.exp(2j * np.pi * tau)

    print("Derived quantities:")
    print(f"  τ = ω₂/ω₁ = {format_complex(tau)}")
    print(f"  |τ| = {abs(tau):.6f}")
    print(f"  arg(τ) = {np.angle(tau):.6f} rad = {np.degrees(np.angle(tau)):.2f}°")
    print(f"  q = exp(2πiτ) magnitude: {abs(q):.6e}")
    print()

    if show_reference:
        omega1_ref, omega2_ref = get_reference_periods(lambda_value)

        if omega1_ref is not None:
            print("Reference (hypergeometric):")
            print(f"  ω₁ = {format_complex(omega1_ref)}")
            print(f"  ω₂ = {format_complex(omega2_ref)}")
            print()

            err1 = compute_error(omega1_pred, omega1_ref)
            err2 = compute_error(omega2_pred, omega2_ref)

            print("Relative Errors:")
            print(f"  ω₁: {err1:.4f}%")
            print(f"  ω₂: {err2:.4f}%")
            print()

    print("=" * 70)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Predict elliptic curve periods using trained PINN model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py
  python predict.py --lambda 0.5
  python predict.py --lambda 0.2 0.3 0.4 0.5
  python predict.py --lambda 0.3 --checkpoint checkpoints/pinn_elliptic_best.pth
  python predict.py --lambda 0.3 --no-reference
        """,
    )

    parser.add_argument(
        "--lambda",
        "-l",
        dest="lambda_values",
        type=float,
        nargs="+",
        default=[0.3],
        help="λ value(s) for elliptic curve (between 0 and 1). Default: 0.3",
    )

    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        default="checkpoints/pinn_elliptic_best.pth",
        help="Path to model checkpoint",
    )

    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="Do not show reference values and errors",
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "mps", "cpu"],
        default=None,
        help="Device to use (default: auto-detect)",
    )

    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = DEVICE

    if args.lambda_values == [0.3]:
        print("Using default λ = 0.3")
        print("(Specify different values with --lambda 0.5 or -l 0.5)")
        print()

    for lam in args.lambda_values:
        if not (0 < lam < 1):
            print(f"Error: λ = {lam} is outside valid range (0, 1)")
            print("The Legendre form requires 0 < λ < 1")
            return

    try:
        model, checkpoint = load_model(args.checkpoint, device)
    except FileNotFoundError:
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        print()
        print("Make sure you've trained a model first by running:")
        print("  python main.py")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    for lam in args.lambda_values:
        predict_single_lambda(
            model, lam, show_reference=not args.no_reference, device=device
        )


if __name__ == "__main__":
    main()