# **Riemann Surfaces: PINN for Elliptic Curve Periods**

**Physics-Informed Neural Network (PINN) for computing periods of elliptic curves given  in Legendre form, using holomorphy constraint and a normalization condition to match known analytic solution.**

This project is part of a series teaching neural networks about algebraic geometry. The periods of a torus are its defining objects. Calculating them from the underlying elliptic curve requires elliptic integrals or one uses the Picard-Fuchs differential equation (see below), which we will use in our PINN.

## Overview

This project trains a neural network to solve the Picard-Fuchs differential equation for periods of elliptic curves. 
For this the elliptic curve has to be given in so-called Legendre form:
```
E_λ: y² = x(x-1)(x-λ),    λ ∈ (0,1)
```
such that the Picard-Fuchs equation is 
```
λ(1-λ) d²ω₁/dλ² + (1-2λ) dω₁/dλ - (1/4)ω₁ = 0
```
This has known analytic solutions in terms of hypergeometric functions, where one demands analyticity at lambda = 0 
as periods are holomorphic functions of the parameters.

Hence, we have three contributions to the loss function

1. **PDE constraint** - Picard-Fuchs equation everywhere
2. **Holomorphy** - Taylor series matching near λ=0
3. **Normalization** - ω₁(0) = π, as we want to match

As there is a known analytic solution, we can then compare our approach nicely. This makes us confident to use the approach 
for higher genus curves, where no such closed solutions exists


## Results

- **Accuracy:** < 0.1% error compared to analytical solution
- **Training time:** ~8 minutes on Apple M4 Max
- **Best validation loss:** ~10⁻³

Example predictions at λ=0.3:
```
PINN:      ω₁ = 3.425225 + 0.000038i
Reference: ω₁ = 3.427779
Error: 0.0745%

PINN:      ω₂ = 0.000100 + 4.147781i
Reference: ω₂ = 4.150726i
Error: 0.0710%
```

## Installation

### Requirements

numpy==2.3.5
scipy==1.16.3
torch==2.9.0


## Usage

### Training

Train a new model with default settings:

```bash
python main.py
```

The script will:
- Train for 10,000 epochs
- Save best model to `checkpoints/pinn_elliptic_best.pth`
- Print progress every 500 epochs
- Run validation every 500 epochs

### Prediction

Predict periods for a given λ value:

```bash
# Single value (default λ=0.3)
python predict.py

# Specific value
python predict.py --lambda 0.5

# Multiple values
python predict.py --lambda 0.1 0.3 0.5 0.7 0.9

# Without reference comparison
python predict.py --lambda 0.3 --no-reference
```

### Custom Training

Modify hyperparameters in `config.py`:

```python
LOSS_WEIGHTS = {
    "pde_weight": 1.0,           # PDE loss weight
    "holomorphy_weight": 100.0,  # Holomorphy loss weight
    "normalization_weight": 50.0, # Normalization loss weight
}

TRAINING_CONFIG = {
    "num_epochs": 10000,
    "learning_rate": 1e-3,
    "num_collocation": 2000,
    "lambda_min": 0.1,
    "lambda_max": 0.9,
}
```

## Project Structure

```
pinn-elliptic-periods/
├── config.py           # Configuration and hyperparameters
├── model.py            # Neural network architecture + loss functions
├── data_utils.py       # Collocation point generation
├── train_utils.py      # Training loop and validation
├── main.py             # Main training script
├── predict.py          # Prediction script
├── .gitignore          # Git ignore rules
└── README.md           # This file
```




## Hyperparameters
I did not do an extensive search over hyperparameter space because my initial configuration already worked really well. I give larger weights inside the overall loss to the boundary conditions. This is standard and usually done as the gradients of the PDE loss are larger than the boundary condition gradient.
### Loss Weights

- `pde_weight = 1.0` - Baseline weight for PDE loss
- `holomorphy_weight = 100.0` - Strong enforcement of Taylor series
- `normalization_weight = 50.0` - Moderate enforcement of normalization

### Training Parameters

- `num_epochs = 10000` - Total training epochs
- `learning_rate = 1e-3` - Adam optimizer learning rate
- `num_collocation = 2000` - Collocation points per epoch
- `lambda_min = 0.1` - Lower bound of domain (avoid singularity at 0)
- `lambda_max = 0.9` - Upper bound of domain (avoid singularity at 1)

### Model Architecture

- Input: 1 (λ value)
- Hidden layers: [64, 64, 64, 64]
- Output: 4 (ω₁_real, ω₁_imag, ω₂_real, ω₂_imag)
- Activation: tanh




## Future Directions

### Genus 2+ Curves

This approach naturally extends to higher genus curves where no analytical solution exists:

1. Replace PDE with genus 2 Picard-Fuchs system
2. Compute Taylor coefficients numerically or use asymptotics
3. Add Riemann bilinear relations as constraints
4. Validate using internal consistency checks


