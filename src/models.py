#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn


class BaselineMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(784, 256)
        self.relu1 = nn.ReLU()

        self.layer2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()

        self.layer3 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)

        x = self.layer1(x)
        x = self.relu1(x)

        x = self.layer2(x)
        x = self.relu2(x)

        x = self.layer3(x)

        return x


class DropoutMLP(nn.Module):
    def __init__(self, dropout_probability=0.2):
        super().__init__()

        self.layer1 = nn.Linear(784, 256)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(p=dropout_probability)

        self.layer2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(p=dropout_probability)

        self.layer3 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)

        x = self.layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.layer2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.layer3(x)

        return x


class BatchNormMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(784, 256, bias=False)
        self.bn1 = nn.BatchNorm1d(256)
        self.relu1 = nn.ReLU()

        self.layer2 = nn.Linear(256, 128, bias=False)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()

        self.layer3 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)

        x = self.layer1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.layer2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        x = self.layer3(x)

        return x


# In[ ]:




