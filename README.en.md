# Optimization and Regularization on Fashion-MNIST

[한국어](README.md) · **English**

## Overview

I wanted to implement the optimization and regularization techniques I had studied and compare how they affected training and image classification accuracy.

I built an MLP to classify Fashion-MNIST images into ten categories. First, I kept the architecture fixed and tried different optimizers. I then used Adam throughout and compared the baseline with three versions of the MLP that used L2 regularization, dropout, and batch normalization, respectively.

The experiments helped me understand why different optimizers need different learning rates. Comparing the baseline with the dropout model also showed me how the stopping rule can affect which model I select.

## 1. Baseline

I flattened each 28 × 28 image into a vector of 784 values and passed it through two hidden layers with 256 and 128 units. I used ReLU after each hidden layer and cross-entropy as the loss function.

I split the 60,000 training images into 50,000 for training and 10,000 for validation (the dev set). I reserved the separate 10,000-image test set for the final evaluation.

After [checking the training loop on 100 images](notebooks/00_sanity_check.ipynb), I implemented [full-batch gradient descent](notebooks/01_baseline.ipynb). Using the entire training set at once gave me one update per epoch. Reducing the batch size to 128 increased that to 391 updates per epoch.

## 2. Optimization

In the [optimizer comparison](notebooks/02_optimization.ipynb), I used PyTorch's `loss.backward()` to compute gradients and wrote the parameter updates for mini-batch gradient descent, Momentum, RMSProp, and Adam.

With a learning rate of 0.1, RMSProp reached 9.95% training accuracy after one epoch. I reinitialized the model with the same seed and lowered the learning rate to 0.001. Training accuracy after one epoch rose to 81.59%. RMSProp scales each update using a moving average of squared gradients, so the same learning rate can produce very different step sizes in RMSProp and mini-batch gradient descent.

I trained each model for 10 epochs with a batch size of 128. Adam had the lowest dev loss at the end of the run.

| Optimizer | Learning rate | Dev loss | Dev accuracy |
| --- | ---: | ---: | ---: |
| Mini-batch GD | 0.1 | 0.3668 | 86.68% |
| Momentum | 0.1 | 0.3448 | 87.32% |
| RMSProp | 0.001 | 0.3375 | 88.18% |
| Adam | 0.001 | 0.3001 | 89.02% |

![Dev loss by epoch for the four optimizers](results/optimizer_dev_loss.png)

## 3. Regularization and Generalization

In the [regularization notebook](notebooks/03_regularization.ipynb), I computed the L2 penalty on the layer weights and added it to the loss. I used PyTorch modules to apply dropout and batch normalization in separate models.

To check how batch normalization works, I kept the first image in a batch fixed and replaced the other 31. In training mode, the first image's output changed because the batch mean and variance changed. In evaluation mode, the output stayed the same because the model used the running statistics from training.

After 10 epochs, the baseline had a lower dev loss than the dropout model (0.3001 vs. 0.3168). For the [final comparison](notebooks/04_final_evaluation.ipynb), I trained each model for up to 50 epochs using Adam with a learning rate of 0.001 and a batch size of 128. I implemented early stopping to end training after five consecutive epochs without improvement and restore the weights with the lowest dev loss.

The table shows each model at its lowest dev loss. Epoch numbers start at 0, as in the notebooks.

| Model | Best epoch | Dev loss | Dev accuracy |
| --- | ---: | ---: | ---: |
| Baseline | 9 | 0.3001 | 89.02% |
| L2 (λ = 0.0001) | 11 | 0.3048 | 88.62% |
| Dropout (p = 0.2) | 21 | 0.2954 | 89.43% |
| Batch Normalization | 9 | 0.3187 | 89.13% |

![Dev loss for each model up to early stopping](results/final_dev_loss_comparison.png)

I selected the dropout model at epoch 21 because it had the lowest dev loss (0.2954). It reached **89.04% test accuracy with a test loss of 0.3204**.

The difference in minimum dev loss between the baseline and dropout was 0.0047. I trained each model once with seed 42, so I don’t know whether the same result would hold with different initial weights.

## Run

Run these commands from the repository root, then open a [notebook](notebooks/) and run its cells in order. To reproduce only the final comparison, start with notebook 04.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Fashion-MNIST downloads to `data/` on the first run. The repository includes [shared code](src/), [optimizer histories](results/optimizer_history.csv), and [model histories](results/model_history.csv). Rerunning notebooks 02 and 04 updates the corresponding CSV files and plots.
