# Optimization and Regularization on Fashion-MNIST

[한국어](README.md) · **English**

## 1. Motivation

After studying optimization, regularization and generalization, I worked through the methods one at a time on a small MLP that classifies images of clothing from Fashion-MNIST. I started with plain gradient descent.

One result stood out. After one epoch on the same data, the same network reached 80.45% training accuracy with mini-batch gradient descent and just 9.95% with RMSProp. With ten classes, the second model was doing about as well as random guessing.

I had used a learning rate of 0.1 for both. **Does the same learning rate give two optimizers a similar step size?**

## 2. Full-batch vs. Mini-batch

I flattened each 28 × 28 image into a vector of length 784 and passed it through two hidden layers with 256 and 128 units, each followed by a ReLU. The output layer produced ten logits. I used cross-entropy as the loss.

Of the 60,000 training images in Fashion-MNIST, I used 50,000 for training and held out 10,000 for model selection. I call the latter the dev set. I kept the separate 10,000-image test set for the final evaluation.

I first tried to [overfit 100 images](notebooks/00_sanity_check.ipynb). If the network struggled to memorize even this small subset, I would have a reason to check the training loop before changing optimizers. At epoch 300 it classified all 100 correctly, so I moved on to the full training set.

With [full-batch gradient descent](notebooks/01_baseline.ipynb), I averaged the loss over all 50,000 images, computed the gradient and updated the parameters once. Even after 100 epochs, that amounts to just 100 updates.

Reducing the batch size to 128 gave me 390 full batches and one last batch of 80 images, or 391 updates per epoch. Mini-batch GD reached 79.79% dev accuracy after its first epoch. The last logged value for full-batch GD, at epoch 90, was 64.12%.

Counting epochs alone misses an important detail. In a single pass through the data, mini-batch GD had already updated the parameters more often than full-batch GD did in all 100 passes.

## 3. Momentum, RMSProp and Adam

In the [optimizer experiments](notebooks/02_optimization.ipynb), I used PyTorch's `loss.backward()` to compute gradients and wrote the parameter updates by hand. Mini-batch GD used the current gradient directly. With Momentum, I kept an exponential moving average of the gradients and stepped in that direction.

Why did the same learning rate work so poorly with RMSProp?

RMSProp keeps a moving average of **squared gradients** for each parameter. For a single parameter with gradient $`g_t`$, the update in the notebook is

```math
s_t = 0.9s_{t-1} + 0.1g_t^2, \qquad
\Delta\theta_t = -\eta\frac{g_t}{\sqrt{s_t}+10^{-8}}.
```

Since $`s_0=0`$, the denominator on the first step is approximately $`\sqrt{0.1}|g_1|`$. Unless the gradient is small enough for the constant in the denominator to matter, its magnitude cancels out.

Take a gradient of 0.01 and a learning rate of 0.1. Mini-batch GD moves the parameter by 0.001. The first RMSProp step moves it by about **0.316**. That's over 300 times as far with the same learning rate.

I reset the model with the same seed and lowered the RMSProp learning rate to 0.001. After one epoch, training accuracy went from 9.95% to 81.59%.

For Adam, I tracked moving averages of both the gradient and its square. Both start at zero, so correcting for the initial bias requires knowing how many updates have taken place. The `step` counter advances once per mini-batch and carries over from one epoch to the next.

```python
with torch.no_grad():
    m.mul_(beta1).add_((1 - beta1) * grad)
    v.mul_(beta2).add_((1 - beta2) * grad.pow(2))

    m_hat = m / (1 - beta1 ** step)
    v_hat = v / (1 - beta2 ** step)
    parameter -= learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)
```

I trained each model for ten epochs with a batch size of 128. The table shows the results after 3,910 updates. The plots and notebooks count epochs from zero.

| Optimizer | Learning rate | Train accuracy | Dev accuracy | Dev loss |
|---|---:|---:|---:|---:|
| Mini-batch GD | 0.1 | 88.00% | 86.68% | 0.3668 |
| Momentum | 0.1 | 89.17% | 87.32% | 0.3448 |
| RMSProp | 0.001 | 91.09% | 88.18% | 0.3375 |
| Adam | 0.001 | 91.70% | 89.02% | 0.3001 |

![Dev loss over ten epochs for the four optimizers](results/optimizer_dev_loss.png)

Adam reached the lowest dev loss under these settings. I kept Adam for the next experiments and looked at how well the network fit the training images and how it performed on images it hadn't seen.

## 4. Regularization and Generalization

The first change in the [regularization notebook](notebooks/03_regularization.ipynb) was to add an L2 penalty to the loss. I summed the squared weights across layers, leaving out the biases, and multiplied the sum by $`\lambda/2`$. I set $`\lambda=10^{-4}`$ and trained for ten epochs.

The gap between training and dev accuracy narrowed from 2.68 to 2.33 percentage points. Yet dev accuracy actually fell slightly, from 89.02% to 88.87%. The gap shrank because training accuracy fell further, from 91.70% to 91.20%. **Did the smaller gap mean the model got better at classifying new images?** In this case, it didn't.

Dropout and Batch Normalization behave differently during training and evaluation. I tried two small experiments to see what this meant for a single image.

- **Dropout.** I placed a Dropout layer after each hidden ReLU. Passing the same input through the model twice in `train()` mode gave different outputs as the mask changed. In `eval()` mode the outputs matched.
- **Batch Normalization.** I placed BatchNorm between each hidden Linear layer and its ReLU. I kept the first image in a batch fixed and replaced the other 31. In `train()` mode, even the first image's output changed. In `eval()` mode the model used the running mean and variance, and the outputs matched.

Both checks ran inside `torch.no_grad()`. With gradient tracking off, Dropout and BatchNorm still followed the model's training or evaluation mode.

## 5. Early Stopping and Model Selection

After ten epochs, the baseline MLP had a dev loss of 0.3001 and the Dropout model had a dev loss of 0.3168. Had I stopped there, I would have picked the baseline.

In a separate 50-epoch run, the Dropout model reached its lowest dev loss at epoch 21. What would happen if I compared each model at its own best epoch?

For the [final comparison](notebooks/04_final_evaluation.ipynb), I trained all four models again from scratch with Adam, a learning rate of 0.001, a batch size of 128 and seed 42. I allowed up to 50 epochs per model. If dev loss went five consecutive epochs without setting a new low, I stopped training and restored the checkpoint with the lowest dev loss.

![Dev loss up to each model's stopping epoch](results/final_dev_loss_comparison.png)

| Model | Selected epoch | Stopping epoch | Dev loss | Dev accuracy |
|---|---:|---:|---:|---:|
| Baseline | 9 | 14 | 0.3001 | 89.02% |
| L2 (λ = 0.0001) | 11 | 16 | 0.3048 | 88.62% |
| Dropout (p = 0.2) | 21 | 26 | **0.2954** | **89.43%** |
| BatchNorm | 9 | 14 | 0.3187 | 89.13% |

At epoch 26, when training stopped, the Dropout model had a dev accuracy of 89.78%. It classified 35 more images out of 10,000 correctly than it did at epoch 21. Yet its dev loss rose from 0.2954 to 0.3070.

Suppose the model classifies a sneaker as an ankle boot both times. If the probability it assigns to the correct class falls from 0.3 to 0.01, both predictions still count as one mistake each. The cross-entropy for that image, however, rises from about 1.20 to 4.61. That's how the average loss can rise even as the model gets more images right.

Following the selection rule, I kept the Dropout model from epoch 21. I evaluated only that checkpoint on the test set, once. It reached **89.04% test accuracy with a test loss of 0.3204**.

The difference in minimum dev loss between the baseline and Dropout was just 0.0047 in a single run. What stood out was how the choice of model changed depending on how long I trained and which metric I used to pick a checkpoint.

## 6. Notebooks

| Notebook | Experiment |
|---|---|
| [00 · Sanity Check](notebooks/00_sanity_check.ipynb) | Check the training loop on 100 images |
| [01 · Baseline](notebooks/01_baseline.ipynb) | Full-batch gradient descent |
| [02 · Optimization](notebooks/02_optimization.ipynb) | Implement four update rules and compare [epoch histories](results/optimizer_history.csv) |
| [03 · Regularization](notebooks/03_regularization.ipynb) | L2, Dropout, early stopping and Batch Normalization |
| [04 · Final Evaluation](notebooks/04_final_evaluation.ipynb) | Compare [training histories](results/model_history.csv), select a checkpoint and evaluate it on the test set |

From the repository root, run

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Each notebook runs independently. To repeat just the final comparison, open 04 and run the cells in order. Fashion-MNIST downloads to `data/` on first use. The notebooks share code in [src/](src/). Running 02 or 04 updates its CSV and plot in [results/](results/). The numbers above come from the original notebook outputs and may vary slightly across environments.
