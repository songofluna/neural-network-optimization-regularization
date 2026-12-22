"""Evaluation and the manual Adam update used in the final comparison."""

import torch


@torch.no_grad()
def evaluate(model, data_loader, criterion):
    """Return mean classification loss and accuracy with dropout disabled."""
    model.eval()
    total_loss = total_correct = total_examples = 0
    for images, labels in data_loader:
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * len(images)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_examples += len(images)
    return total_loss / total_examples, total_correct / total_examples


def train_one_epoch_adam(
    model, data_loader, criterion, learning_rate, first_moments, second_moments,
    beta1, beta2, epsilon, step, l2_lambda=0.0,
):
    """Update moments in place and carry the mini-batch count across epochs."""
    model.train()
    total_loss = total_correct = total_examples = 0

    for images, labels in data_loader:
        outputs = model(images)
        data_loss = criterion(outputs, labels)
        loss = data_loss
        if l2_lambda:
            # Penalize weights only. The penalty is part of the gradient Adam sees.
            penalty = sum(
                p.pow(2).sum() for name, p in model.named_parameters() if "weight" in name
            )
            loss = data_loss + (l2_lambda / 2) * penalty
        loss.backward()

        step += 1
        with torch.no_grad():
            for parameter, m, v in zip(model.parameters(), first_moments, second_moments):
                grad = parameter.grad
                m.mul_(beta1).add_((1 - beta1) * grad)
                v.mul_(beta2).add_((1 - beta2) * grad.pow(2))

                m_hat = m / (1 - beta1 ** step)
                v_hat = v / (1 - beta2 ** step)
                parameter -= learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)
                grad.zero_()

        # Report cross-entropy on the same scale for all models.
        total_loss += data_loss.item() * len(images)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_examples += len(images)

    return total_loss / total_examples, total_correct / total_examples, step


def train_one_epoch_adam_l2(
    model, data_loader, criterion, learning_rate, first_moments, second_moments,
    beta1, beta2, epsilon, step, l2_lambda,
):
    """Keep the L2 call signature used in the notebooks."""
    return train_one_epoch_adam(
        model, data_loader, criterion, learning_rate, first_moments, second_moments,
        beta1, beta2, epsilon, step, l2_lambda=l2_lambda,
    )
