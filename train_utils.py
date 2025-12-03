"""Training utilities with validation."""

import torch
from data_utils import generate_collocation_points



def validate(
    model,
    loss_fn_pde,
    holomorphy_fn,
    normalization_fn,
    num_validation,
    lambda_min,
    lambda_max,
    device,
):
    """
    Run validation on separate collocation points.

    Args:
        model: The neural network model.
        loss_fn_pde: Function to compute PDE loss.
        holomorphy_fn: Function to compute holomorphy loss.
        normalization_fn: Function to compute normalization loss.
        num_validation: Number of validation collocation points.
        lambda_min: Minimum λ value.
        lambda_max: Maximum λ value.
        device: Device for computation.

    Returns:
        Dictionary with loss values.
    """
    model.eval()

    lam_val = generate_collocation_points(
        num_validation, lambda_min, lambda_max, device
    )

    pde_loss = loss_fn_pde(model, lam_val)
    holo_loss = holomorphy_fn(model)
    norm_loss = normalization_fn(model)

    total_loss = pde_loss + holo_loss + norm_loss

    losses = {
        "pde_loss": pde_loss.item(),
        "holo_loss": holo_loss.item(),
        "norm_loss": norm_loss.item(),
        "total_loss": total_loss.item(),
    }

    model.train()
    return losses


def train_loop(
    model,
    optimizer,
    loss_fn_pde,
    holomorphy_fn,
    normalization_fn,
    num_epochs,
    num_collocation,
    lambda_min,
    lambda_max,
    pde_weight=1.0,
    holo_weight=100.0,
    norm_weight=50.0,
    print_every=500,
    validate_every=500,
    num_validation=1000,
    device=None,
    checkpoint_callback=None,
):
    """
    Main training loop with validation and holomorphy constraints.

    Args:
        model: Neural network model.
        optimizer: Optimizer.
        loss_fn_pde: Function to compute PDE loss.
        holomorphy_fn: Function to compute holomorphy loss.
        normalization_fn: Function to compute normalization loss.
        num_epochs: Number of training epochs.
        num_collocation: Number of collocation points per epoch.
        lambda_min: Minimum λ value.
        lambda_max: Maximum λ value.
        pde_weight: Weight for PDE loss.
        holo_weight: Weight for holomorphy loss.
        norm_weight: Weight for normalization loss.
        print_every: Print progress every N epochs.
        validate_every: Run validation every N epochs.
        num_validation: Number of validation collocation points.
        device: Device for computation.
        checkpoint_callback: Function called when validation improves.

    Returns:
        Training history dictionary.
    """
    if device is None:
        device = torch.device("cpu")

    print("Starting PINN training with holomorphy constraints...")
    print(f"  Epochs: {num_epochs}")
    print(f"  Collocation points per epoch: {num_collocation}")
    print(f"  Validation every: {validate_every} epochs")
    print(f"  Validation points: {num_validation}")
    print(f"  λ range: [{lambda_min}, {lambda_max}]")
    print(f"  Loss weights: PDE={pde_weight}, Holo={holo_weight}, Norm={norm_weight}")
    print(f"  Device: {device}")
    print()

    history = {
        "train_pde_loss": [],
        "train_holo_loss": [],
        "train_norm_loss": [],
        "train_total_loss": [],
        "val_pde_loss": [],
        "val_holo_loss": [],
        "val_norm_loss": [],
        "val_total_loss": [],
        "val_epochs": [],
        "best_val_loss": float("inf"),
        "best_epoch": 0,
    }

    for epoch in range(1, num_epochs + 1):
        lam = generate_collocation_points(
            num_collocation, lambda_min, lambda_max, device
        )

        pde_loss = loss_fn_pde(model, lam)
        holo_loss = holomorphy_fn(model)
        norm_loss = normalization_fn(model)

        total_loss = (
            pde_weight * pde_loss + holo_weight * holo_loss + norm_weight * norm_loss
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        history["train_pde_loss"].append(pde_loss.item())
        history["train_holo_loss"].append(holo_loss.item())
        history["train_norm_loss"].append(norm_loss.item())
        history["train_total_loss"].append(total_loss.item())

        if epoch % validate_every == 0:
            val_losses = validate(
                model,
                loss_fn_pde,
                holomorphy_fn,
                normalization_fn,
                num_validation,
                lambda_min,
                lambda_max,
                device,
            )

            history["val_pde_loss"].append(val_losses["pde_loss"])
            history["val_holo_loss"].append(val_losses["holo_loss"])
            history["val_norm_loss"].append(val_losses["norm_loss"])
            history["val_total_loss"].append(val_losses["total_loss"])
            history["val_epochs"].append(epoch)

            if val_losses["total_loss"] < history["best_val_loss"]:
                history["best_val_loss"] = val_losses["total_loss"]
                history["best_epoch"] = epoch

                if checkpoint_callback is not None:
                    checkpoint_callback(epoch, val_losses["total_loss"], history)

        if epoch % print_every == 0:
            print(f"Epoch {epoch}/{num_epochs}")
            print(
                f"  Train - PDE: {pde_loss.item():.6e}, Holo: {holo_loss.item():.6e}, "
                f"Norm: {norm_loss.item():.6e}, Total: {total_loss.item():.6e}"
            )

            if epoch % validate_every == 0:
                print(
                    f"  Val   - PDE: {val_losses['pde_loss']:.6e}, Holo: {val_losses['holo_loss']:.6e}, "
                    f"Norm: {val_losses['norm_loss']:.6e}, Total: {val_losses['total_loss']:.6e}"
                )

                if val_losses["total_loss"] == history["best_val_loss"]:
                    print("  ★ New best validation loss!")

                print(
                    f"  Best  - Val Loss: {history['best_val_loss']:.6e} (epoch {history['best_epoch']})"
                )
            print()

    print("Training complete!")
    print(
        f"Best validation loss: {history['best_val_loss']:.6e} at epoch {history['best_epoch']}"
    )
    print()

    return history
