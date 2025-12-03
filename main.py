"""Main training script for the PINN."""

import torch
import os
from datetime import datetime

from config import (
    MODEL_CONFIG,
    TRAINING_CONFIG,
    LOSS_WEIGHTS,
    HOLOMORPHY_CONFIG,
    DEVICE,
    print_config,
    get_config,
)
from model import PeriodPINN, picard_fuchs_loss, holomorphy_loss, normalization_loss
from train_utils import train_loop


print_config()

print("Initializing model...")
model = PeriodPINN(layers=MODEL_CONFIG["layers"], activation=MODEL_CONFIG["activation"])
print(f"Model created with architecture: {MODEL_CONFIG['layers']}")

model = model.to(DEVICE)
print(f"Model moved to device: {DEVICE}")
print()

print("Setting up optimizer...")
optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_CONFIG["learning_rate"])
print(f"Optimizer: Adam with lr={TRAINING_CONFIG['learning_rate']}")
print()


def holomorphy_fn(model):
    """Wrapper for holomorphy loss with fixed parameters."""
    return holomorphy_loss(
        model,
        lambda_near_zero=HOLOMORPHY_CONFIG["lambda_near_zero"],
        taylor_coeffs=HOLOMORPHY_CONFIG,
        device=DEVICE,
    )


def normalization_fn(model):
    """Wrapper for normalization loss with fixed parameters."""
    return normalization_loss(
        model, lambda_near_zero=HOLOMORPHY_CONFIG["lambda_near_zero"], device=DEVICE
    )


print("=" * 70)
print("Starting Training")
print("=" * 70)
print()

os.makedirs("checkpoints", exist_ok=True)

best_checkpoint_path = "checkpoints/pinn_elliptic_best.pth"
previous_best_val_loss = float("inf")

if os.path.exists(best_checkpoint_path):
    try:
        previous_checkpoint = torch.load(best_checkpoint_path, map_location="cpu")
        previous_best_val_loss = previous_checkpoint.get("best_val_loss", float("inf"))
        print(f"Found existing best model with val loss: {previous_best_val_loss:.6e}")
        print("Will only save if new model is better!")
        print()
    except:
        print("Could not load existing checkpoint, will create new one")
        print()

best_val_loss = float("inf")


def save_best_checkpoint(epoch, val_loss, history):
    """Callback to save checkpoint when validation loss improves."""
    global best_val_loss, previous_best_val_loss

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        if val_loss < previous_best_val_loss:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "config": get_config(),
                "val_loss": val_loss,
                "best_val_loss": history["best_val_loss"],
                "best_epoch": history["best_epoch"],
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            }

            torch.save(checkpoint, best_checkpoint_path)
            print(f"    → ★ Global best! Checkpoint saved: {best_checkpoint_path}")
        else:
            print(
                f"    → Best in this run, but not better than previous runs ({previous_best_val_loss:.6e})"
            )


history = train_loop(
    model=model,
    optimizer=optimizer,
    loss_fn_pde=picard_fuchs_loss,
    holomorphy_fn=holomorphy_fn,
    normalization_fn=normalization_fn,
    num_epochs=TRAINING_CONFIG["num_epochs"],
    num_collocation=TRAINING_CONFIG["num_collocation"],
    lambda_min=TRAINING_CONFIG["lambda_min"],
    lambda_max=TRAINING_CONFIG["lambda_max"],
    pde_weight=LOSS_WEIGHTS["pde_weight"],
    holo_weight=LOSS_WEIGHTS["holomorphy_weight"],
    norm_weight=LOSS_WEIGHTS["normalization_weight"],
    print_every=TRAINING_CONFIG["print_every"],
    validate_every=TRAINING_CONFIG["validate_every"],
    num_validation=TRAINING_CONFIG["num_validation"],
    device=DEVICE,
    checkpoint_callback=save_best_checkpoint,
)

print("Saving final model...")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_checkpoint_path = f"checkpoints/pinn_elliptic_final_{timestamp}.pth"

final_checkpoint = {
    "epoch": TRAINING_CONFIG["num_epochs"],
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "history": history,
    "config": get_config(),
    "best_val_loss": history["best_val_loss"],
    "best_epoch": history["best_epoch"],
    "final_train_losses": {
        "pde_loss": history["train_pde_loss"][-1],
        "holo_loss": history["train_holo_loss"][-1],
        "norm_loss": history["train_norm_loss"][-1],
        "total_loss": history["train_total_loss"][-1],
    },
    "final_val_losses": {
        "pde_loss": history["val_pde_loss"][-1],
        "holo_loss": history["val_holo_loss"][-1],
        "norm_loss": history["val_norm_loss"][-1],
        "total_loss": history["val_total_loss"][-1],
    },
    "timestamp": timestamp,
}

torch.save(final_checkpoint, final_checkpoint_path)
print(f"✓ Final model saved: {final_checkpoint_path}")
print()

print("=" * 70)
print("Training Summary")
print("=" * 70)
print()
print(
    f"Best Validation Loss: {history['best_val_loss']:.6e} (epoch {history['best_epoch']})"
)
print()
print("Final Training Losses:")
print(f"  PDE:   {history['train_pde_loss'][-1]:.6e}")
print(f"  Holo:  {history['train_holo_loss'][-1]:.6e}")
print(f"  Norm:  {history['train_norm_loss'][-1]:.6e}")
print(f"  Total: {history['train_total_loss'][-1]:.6e}")
print()
print("Final Validation Losses:")
print(f"  PDE:   {history['val_pde_loss'][-1]:.6e}")
print(f"  Holo:  {history['val_holo_loss'][-1]:.6e}")
print(f"  Norm:  {history['val_norm_loss'][-1]:.6e}")
print(f"  Total: {history['val_total_loss'][-1]:.6e}")
print()

if history["best_val_loss"] < previous_best_val_loss:
    print(f"✓ Best model (val loss={history['best_val_loss']:.6e}) saved to:")
    print(f"  {best_checkpoint_path}")
else:
    print(f"✓ Previous best model (val loss={previous_best_val_loss:.6e}) retained")

print()
print(f"✓ Final model saved to: {final_checkpoint_path}")
print()
print("=" * 70)
