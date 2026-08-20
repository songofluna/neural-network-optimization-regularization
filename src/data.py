#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


# In[2]:


def get_fashion_mnist_loaders(
    data_dir="../data",
    batch_size=128,
    seed=42
):
    # 1. transform 정의
    transform = transforms.ToTensor()
    # 2. FashionMNIST 전체 training dataset 다운로드
    #    train=True
    train_full = datasets.FashionMNIST(
    root=data_dir,
    train=True,
    download=True,
    transform=transform
    )

    # 3. test dataset 다운로드
    #    train=False
    test_dataset = datasets.FashionMNIST(
    root=data_dir,
    train=False,
    download=True,
    transform=transform
    )
    # 4. generator를 seed로 고정
    split_generator = torch.Generator().manual_seed(seed)
    # 5. 60000개를
    #    train 50000 / dev 10000으로 random_split
    train_dataset, dev_dataset = random_split(
    train_full,
    [50000, 10000],
    generator=split_generator
    )
    
    train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
    )

    train_eval_loader = DataLoader(
    train_dataset,
    batch_size=50000,
    shuffle=False
    )

    dev_loader = DataLoader(
    dev_dataset,
    batch_size=10000,
    shuffle=False
    )

    test_loader = DataLoader(
    test_dataset,
    batch_size=10000,
    shuffle=False
    )
    

    return (
        train_loader,
        train_eval_loader,
        dev_loader,
        test_loader
    )


# In[ ]:




