#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch


def evaluate(model, data_loader, criterion):
    model.eval()

    total_loss = 0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = len(images)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)
            total_correct += (predictions == labels).sum().item()
            total_examples += batch_size

    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples

    return average_loss, accuracy


# In[2]:


def train_one_epoch_adam(
    model,
    data_loader,
    criterion,
    learning_rate,
    first_moments,
    second_moments,
    beta1,
    beta2,
    epsilon,
    step
):
    model.train()

    total_loss = 0
    total_correct = 0
    total_examples = 0

    for images, labels in data_loader:

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        step += 1

        with torch.no_grad():
            for parameter, first_moment, second_moment in zip(
                model.parameters(),
                first_moments,
                second_moments
            ):

                first_moment.mul_(beta1)
                first_moment.add_(
                    (1 - beta1) * parameter.grad
                )

                second_moment.mul_(beta2)
                second_moment.add_(
                    (1 - beta2) * parameter.grad.pow(2)
                )

                first_moment_corrected = (
                    first_moment / (1 - beta1 ** step)
                )

                second_moment_corrected = (
                    second_moment / (1 - beta2 ** step)
                )

                parameter -= (
                    learning_rate
                    * first_moment_corrected
                    / (
                        torch.sqrt(second_moment_corrected)
                        + epsilon
                    )
                )

        for parameter in model.parameters():
            parameter.grad.zero_()

        batch_size = len(images)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        total_correct += (
            predictions == labels
        ).sum().item()

        total_examples += batch_size

    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples

    return average_loss, accuracy, step


# In[ ]:


def train_one_epoch_adam_l2(
    model,
    data_loader,
    criterion,
    learning_rate,
    first_moments,
    second_moments,
    beta1,
    beta2,
    epsilon,
    step,
    l2_lambda
):
    model.train()

    total_loss = 0
    total_correct = 0
    total_examples = 0

    for images, labels in data_loader:

        outputs = model(images)
        data_loss = criterion(outputs, labels)
        l2_penalty = 0
        for name, parameter in model.named_parameters():
            if "weight" in name:
                l2_penalty += parameter.pow(2).sum()
        regularized_loss = data_loss + (l2_lambda)/2 * l2_penalty
        regularized_loss.backward()

        step += 1

        with torch.no_grad():
            for parameter, first_moment, second_moment in zip(
                model.parameters(),
                first_moments,
                second_moments
            ):

                first_moment.mul_(beta1)
                first_moment.add_(
                    (1 - beta1) * parameter.grad
                )

                second_moment.mul_(beta2)
                second_moment.add_(
                    (1 - beta2) * parameter.grad.pow(2)
                )

                first_moment_corrected = (
                    first_moment / (1 - beta1 ** step)
                )

                second_moment_corrected = (
                    second_moment / (1 - beta2 ** step)
                )

                parameter -= (
                    learning_rate
                    * first_moment_corrected
                    / (
                        torch.sqrt(second_moment_corrected)
                        + epsilon
                    )
                )

        for parameter in model.parameters():
            parameter.grad.zero_()

        batch_size = len(images)

        total_loss += data_loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        total_correct += (
            predictions == labels
        ).sum().item()

        total_examples += batch_size

    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples

    return average_loss, accuracy, step

