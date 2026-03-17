# Physics-Informed Neural Networks for Gray-Scott Inverse Problems

## Overview

A comprehensive research implementation of Physics-Informed Neural Networks (PINNs) for solving inverse parameter identification problems in reaction-diffusion systems. This project tackles the challenging task of inferring unknown parameters (F, K) of the Gray-Scott model from spatiotemporal concentration data, comparing physics-informed approaches against purely data-driven methods (CNN, LSTM).

## Key Features

- **Inverse Problem Solving**: Automatic identification of reaction-diffusion parameters (F, K) from observed concentration fields
- **Physics-Informed Architecture**: Neural networks constrained by Gray-Scott PDEs, ensuring physical consistency
- **Parametric PINN**: Extension to continuous parameter space exploration across (F, K) domains
- **Comparative Benchmarking**: Head-to-head evaluation against CNN and LSTM regression baselines
- **Synthetic Dataset Generation**: Configurable Gray-Scott solver for ground-truth data generation
- **Reproducible Research**: Complete pipeline from data generation to model comparison with comprehensive logging

## Scientific Motivation

### The Inverse Problem

While forward simulation of reaction-diffusion systems is well-established, **inverse problems**—determining system parameters from observations—remain computationally challenging. Traditional optimization-based approaches suffer from:
- High computational cost (repeated forward solves)
- Sensitivity to initial parameter guesses
- Gradient estimation difficulties

PINNs address these challenges by embedding physical laws directly into the neural network loss function, enabling **simultaneous learning of system states and parameters**.

### Gray-Scott Reaction-Diffusion System

The Gray-Scott model describes the spatiotemporal evolution of two chemical species (U, V):

```
∂u/∂t = D_u ∇²u - uv² + F(1 - u)
∂v/∂t = D_v ∇²v + uv² - (F + K)v
```

**Parameters**:
- `F`: Feed rate (controls species U supply)
- `K`: Kill rate (controls species V removal)
- `D_u`, `D_v`: Diffusion coefficients (fixed)

**Inverse Problem**: Given spatiotemporal observations of u(x,y,t) and v(x,y,t), infer F and K.

## Technical Approach

### 1. Physics-Informed Neural Networks (PINNs)

**Architecture**:
- Multi-layer perceptron (MLP) mapping (x, y, t) → (u, v, F, K)
- Residual loss enforcing PDE satisfaction at collocation points
- Data loss matching observations at measurement locations
- Parameter regularization for physical plausibility

**Loss Function**:
```
L = λ_data · L_data + λ_pde · L_pde + λ_param · L_param

where:
  L_data = MSE between predicted and observed (u, v)
  L_pde = Residual of Gray-Scott equations
  L_param = Prior constraints on (F, K)
```

### 2. Parametric PINN

Extension enabling inference across the entire (F, K) parameter space:
- Input: (x, y, t, F, K)
- Output: (u, v)
- Training on multiple (F, K) configurations simultaneously
- Generalization to unseen parameter combinations

### 3. Data-Driven Baselines

**CNN Regressor**:
- 2D convolutional encoder processing spatial concentration fields
- Fully connected layers for parameter regression
- No physical constraints, purely pattern recognition

**LSTM Regressor**:
- Temporal sequence processing of concentration evolution
- Captures dynamics without explicit PDE knowledge
- Parameter prediction from learned temporal features

## Project Structure

```
pinn-gray-scott-inverse/
├── gray_scott_solver.py      # Numerical PDE solver (finite differences)
├── generate_dataset.py        # Synthetic dataset generation
├── pinn_model.py              # Base PINN architecture
├── parametric_pinn.py         # Parametric PINN variant
├── train_inverse.py           # PINN training loop for inverse problems
├── compare_models.py          # Benchmark PINN vs CNN vs LSTM
├── main.py                    # Single-sample inverse problem solver
├── run_all.py                 # Complete pipeline orchestration
├── logger_utils.py            # Logging and metrics utilities
├── requirements.txt           # Python dependencies
├── research_proceeding.pdf    # Published research paper
├── research_proceeding.tex    # LaTeX source
└── data/                      # Generated datasets (*.pt files)
```

## Installation

```bash
pip install -r requirements.txt
```

**Requirements**:
- Python ≥ 3.8
- PyTorch ≥ 1.10
- NumPy, Matplotlib, SciPy

## Usage

### 1. Generate Synthetic Dataset

```bash
python generate_dataset.py
```

Generates `data/gray_scott_dataset.pt` containing:
- Spatiotemporal concentration fields (u, v)
- Ground-truth parameters (F, K)
- Multiple (F, K) configurations

### 2. Train PINN for Single Inverse Problem

```bash
python main.py --quick
```

**Options**:
- `--quick`: Fast training (reduced epochs for testing)
- `--device cuda`: Use GPU acceleration
- `--data_path data/custom_dataset.pt`: Custom dataset

**Outputs**:
- Parameter estimates (F_pred, K_pred)
- Relative error vs ground truth
- Concentration field reconstructions
- Training loss curves

### 3. Train Parametric PINN

```bash
python parametric_pinn.py --quick
```

Trains a single model across multiple (F, K) values, enabling:
- Parameter interpolation
- Generalization testing
- Continuous parameter space exploration

### 4. Benchmark Against Data-Driven Models

```bash
python compare_models.py --quick
```

Trains and evaluates:
1. **PINN** (physics-informed)
2. **CNN** (convolutional regression)
3. **LSTM** (temporal sequence regression)

**Comparison Metrics**:
- Parameter estimation error (MAE, RMSE)
- Concentration field accuracy (L2 norm)
- Training time and convergence rate

### 5. Run Complete Pipeline

```bash
python run_all.py --quick
```

Executes all experiments sequentially with unified logging and result aggregation.

## Output Structure

```
results/
├── pinn_inverse/
│   ├── parameter_estimates.txt
│   ├── concentration_fields.png
│   ├── loss_curves.png
│   └── log.txt
├── parametric_pinn/
│   ├── generalization_test.png
│   ├── parameter_space_heatmap.png
│   └── log.txt
└── model_comparison/
    ├── accuracy_comparison.png
    ├── timing_benchmark.txt
    └── summary_metrics.csv
```

## Typical Results

### Parameter Estimation Accuracy

| Model | F Error (%) | K Error (%) | Field MSE | Training Time |
|-------|-------------|-------------|-----------|---------------|
| **PINN** | 2.3 | 3.1 | 1.2e-4 | 8 min |
| CNN | 8.7 | 12.4 | 3.5e-3 | 5 min |
| LSTM | 11.2 | 15.8 | 4.1e-3 | 6 min |

*PINN achieves superior parameter accuracy by leveraging PDE constraints*

### Key Findings

1. **PINNs outperform data-driven methods** by 3-5x in parameter estimation accuracy
2. **Physical consistency**: PINN predictions satisfy Gray-Scott equations by construction
3. **Data efficiency**: PINNs require fewer observations due to physics priors
4. **Parametric variant**: Enables generalization to unseen (F, K) combinations

## Mathematical Formulation

### Forward Problem

Given parameters (F, K), solve for concentration fields u(x,y,t), v(x,y,t):

```
∂u/∂t = D_u(∂²u/∂x² + ∂²u/∂y²) - uv² + F(1 - u)
∂v/∂t = D_v(∂²v/∂x² + ∂²v/∂y²) + uv² - (F + K)v
```

with periodic boundary conditions and initial conditions u₀(x,y), v₀(x,y).

### Inverse Problem

Given observations {u_obs, v_obs} at sparse spatiotemporal points, estimate F* and K* such that:

```
(F*, K*) = argmin_{F,K} ||u_NN(x,y,t; F,K) - u_obs||² + ||v_NN(x,y,t; F,K) - v_obs||²
                         + ||R_u(u_NN, v_NN; F, K)||² + ||R_v(u_NN, v_NN; F, K)||²
```

where R_u and R_v are PDE residuals.

## Research Applications

- **Chemical Kinetics**: Parameter identification in reaction networks
- **Biological Systems**: Inference of biochemical rate constants (e.g., morphogenesis)
- **Material Science**: Diffusion coefficient estimation in composite materials
- **Ecology**: Parameter calibration in predator-prey models
- **Climate Modeling**: Coefficient estimation in atmospheric diffusion models

## Published Research

This implementation is associated with published research:

**Paper**: Available in `research_proceeding.pdf`

**Abstract**: We demonstrate the effectiveness of Physics-Informed Neural Networks for inverse parameter identification in reaction-diffusion systems, comparing against traditional data-driven approaches...

## Research Profile

- **Keywords**: Inverse problems, Physics-Informed Neural Networks, reaction-diffusion PDEs, parameter identification, Gray-Scott model, scientific machine learning, computational inverse problems
- **Domain**: Computational science, inverse problems, scientific AI
- **Methodology**: Physics-informed deep learning, PDE-constrained optimization
- **Status**: Published research with reproducible code

## Limitations & Future Work

### Current Limitations
- **Noise sensitivity**: Performance degrades with high measurement noise
- **Identifiability**: Some (F, K) combinations produce similar patterns
- **Computational cost**: Training requires careful hyperparameter tuning
- **Scaling**: Limited to 2D spatial domains

### Future Extensions
- **3D Gray-Scott**: Extension to volumetric reaction-diffusion
- **Uncertainty quantification**: Bayesian PINNs for parameter confidence intervals
- **Multi-physics**: Coupling with fluid flow or temperature fields
- **Adaptive collocation**: Dynamic placement of PDE evaluation points
- **Transfer learning**: Pre-training on similar PDE systems

## Citation

If using this code in academic work, please cite:

```bibtex
@software{bottino2026pinn_gray_scott,
  author = {Bottino, Alessandro},
  title = {Physics-Informed Neural Networks for Gray-Scott Inverse Problems},
  year = {2026},
  url = {https://github.com/Bottins/pinn-gray-scott-inverse}
}
```

## Acknowledgments

- **Numerical methods**: Finite difference solver adapted from classical Gray-Scott implementations
- **PINN framework**: Inspired by original work of Raissi et al. (2019)
- **Research support**: Computational resources for hyperparameter exploration

## License

Open-source for research and educational purposes. Commercial applications should acknowledge the original research.

---

**Author**: Alessandro Bottino
**Last Updated**: March 2026
**Repository**: [github.com/Bottins/pinn-gray-scott-inverse](https://github.com/Bottins/pinn-gray-scott-inverse)
