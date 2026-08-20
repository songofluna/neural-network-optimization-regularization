# Neural Network Optimization and Regularization on Fashion-MNIST

A hands-on deep learning project exploring how optimization and regularization techniques affect the training and generalization of a multilayer perceptron on Fashion-MNIST.

The goal of this project is not to achieve state-of-the-art performance. Instead, it focuses on implementing core neural network training algorithms, connecting their mathematical update rules to code, and comparing their behavior through controlled experiments.

## Overview

This project trains a multilayer perceptron on the Fashion-MNIST dataset and progressively investigates different approaches to neural network training.

The experiments cover:

- Full-batch gradient descent
- Mini-batch gradient descent
- Momentum
- RMSProp
- Adam
- L2 regularization
- Dropout
- Early stopping
- Batch normalization
- Development-set-based model selection
- Final test evaluation

Several optimization algorithms, including Momentum, RMSProp, and Adam, were implemented manually rather than using built-in PyTorch optimizers.

## Dataset

Fashion-MNIST contains 70,000 grayscale images of clothing items from 10 classes.

The dataset was divided into:

| Split | Number of Examples |
|---|---:|
| Training | 50,000 |
| Development | 10,000 |
| Test | 10,000 |

The development set was used for model selection and early stopping.

The test set was kept separate from the model-selection process and evaluated only after the final model had been selected.

## Baseline Model

The baseline model is a fully connected neural network with two hidden layers.

```text
Input: 28 × 28 image
        ↓
Flatten
        ↓
Linear(784 → 256)
        ↓
ReLU
        ↓
Linear(256 → 128)
        ↓
ReLU
        ↓
Linear(128 → 10)
```

Variants of this architecture were later constructed using Dropout and Batch Normalization.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 00_sanity_check.ipynb
│   ├── 01_baseline.ipynb
│   ├── 02_optimization.ipynb
│   ├── 03_regularization.ipynb
│   └── 04_final_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   └── training.py
│
├── results/
│   └── final_dev_loss_comparison.png
│
└── data/
    └── .gitkeep
```

## Notebook Guide

### `00_sanity_check.ipynb`

Checks that the basic neural network pipeline works correctly before running larger experiments.

This includes:

- Fashion-MNIST loading and splitting
- Model forward pass
- Loss computation
- Basic shape checks
- Small-dataset overfitting sanity check

### `01_baseline.ipynb`

Constructs the initial neural network training pipeline and establishes a simple gradient-descent baseline.

### `02_optimization.ipynb`

Studies neural network optimization by implementing and comparing:

- Mini-batch gradient descent
- Momentum
- RMSProp
- Adam

The optimizer update rules are implemented manually to examine their internal mechanisms rather than treating them as black-box PyTorch utilities.

The Adam implementation explicitly maintains:

- First moment estimates
- Second moment estimates
- Global optimization step
- Bias-corrected moment estimates
- Parameter updates

### `03_regularization.ipynb`

Investigates several techniques related to regularization and training stability:

- L2 regularization
- Dropout
- Early stopping
- Batch normalization

The notebook also examines the difference between training and evaluation behavior for Dropout and Batch Normalization.

### `04_final_evaluation.ipynb`

Retrains all candidate models using a common experimental protocol.

Each model is evaluated using development loss, and the best development checkpoint is restored using early stopping.

After candidate comparison is complete, the selected model is evaluated once on the test set.

## Final Experimental Protocol

The final comparison used the following common settings:

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Maximum epochs | 50 |
| Early stopping patience | 5 |
| Model selection criterion | Development loss |
| Random seed | 42 |

Additional model-specific settings were:

| Model | Setting |
|---|---|
| L2 | λ = 1e-4 |
| Dropout | p = 0.2 |
| BatchNorm | Batch normalization after hidden linear layers |

The test set was not used during model or checkpoint selection.

## Final Candidate Comparison

The best checkpoint for each candidate was selected according to development loss.

| Model | Best Epoch | Best Dev Loss | Dev Accuracy |
|---|---:|---:|---:|
| Baseline | 9 | 0.3001 | 89.02% |
| L2 | 11 | 0.3048 | 88.62% |
| Dropout | 21 | **0.2954** | **89.43%** |
| BatchNorm | 9 | 0.3187 | 89.13% |

Under this experimental protocol, the Dropout model achieved the lowest development loss and was therefore selected as the final model.

## Development Loss Curves

The following figure shows the development-loss trajectories of the four candidate models until early stopping.

![Development Loss Comparison](results/final_dev_loss_comparison.png)

The models stop at different epochs because the same early-stopping rule was applied independently to each candidate.

The Dropout model trained for longer before stopping and reached the lowest development loss among the tested configurations.

## Final Test Evaluation

After the Dropout model had been selected using only development-set performance, its best checkpoint was evaluated on the test set.

| Metric | Result |
|---|---:|
| Best Development Loss | 0.2954 |
| Development Accuracy | 89.43% |
| Test Loss | 0.3204 |
| Test Accuracy | **89.04%** |

The development and test accuracies differ by approximately 0.39 percentage points.

The test result was not used to modify the model or choose additional hyperparameters.

## Key Observations

- Mini-batch training provides substantially more frequent parameter updates than full-batch training and led to much faster optimization in this experiment.
- Momentum, RMSProp, and Adam produce different optimization trajectories by modifying how gradient information is accumulated and scaled.
- Adam performed substantially better than the original full-batch baseline under the settings used in this project.
- L2 regularization slightly reduced model fitting but did not improve final development performance with the tested regularization strength.
- Dropout required longer training but achieved the lowest development loss among the final candidate models.
- Early stopping provided a systematic way to restore the checkpoint with the best development performance rather than simply using the final training epoch.
- Batch Normalization accelerated optimization early in training, although it did not achieve the lowest final development loss.
- The epoch with the highest development accuracy does not necessarily coincide with the epoch with the lowest development cross-entropy loss.

## Code Organization

The project initially implemented most components directly inside notebooks to make the training process explicit.

After the main experiments were completed, reusable components were refactored into the `src/` directory.

```text
src/
├── data.py
├── models.py
└── training.py
```

`data.py` contains the Fashion-MNIST data pipeline.

`models.py` contains the baseline, Dropout, and BatchNorm model definitions.

`training.py` contains reusable training and evaluation utilities.

The notebooks retain the detailed implementations and experiments so that the development process remains visible.

## Limitations

The experiments were intentionally limited in scope.

In particular, this project uses:

- A single random seed
- A single neural network scale
- A limited number of manually selected hyperparameter values
- No systematic hyperparameter search

Therefore, the results should not be interpreted as evidence that one optimization or regularization method is universally superior to another.

For example, the result that Dropout achieved the lowest development loss only applies to the experimental protocol used in this repository.

## Requirements

The project uses:

- Python
- PyTorch
- torchvision
- NumPy
- pandas
- matplotlib
- Jupyter Notebook

Install the required packages with:

```bash
pip install -r requirements.txt
```

## Running the Project

The notebooks are intended to be read in the following order:

```text
00_sanity_check.ipynb
        ↓
01_baseline.ipynb
        ↓
02_optimization.ipynb
        ↓
03_regularization.ipynb
        ↓
04_final_evaluation.ipynb
```

Fashion-MNIST is downloaded automatically when the data-loading function is executed.

## Purpose

This repository was created as a hands-on study of neural network optimization, regularization, and model selection.

Rather than relying entirely on high-level training APIs, the project emphasizes the connection between mathematical training algorithms and their actual implementation.

The main objective was to build a complete experimental workflow:

```text
Model construction
        ↓
Gradient-based optimization
        ↓
Optimizer comparison
        ↓
Regularization
        ↓
Early stopping
        ↓
Development-set model selection
        ↓
Final test evaluation
```
