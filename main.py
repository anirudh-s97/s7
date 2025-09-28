#!/usr/bin/env python3
"""
MNIST CNN Training Script with Advanced Augmentations

This script trains a CNN on the MNIST dataset with specialized augmentations
to handle common misclassification cases.
Run with: python main.py
"""

import torch
import argparse
import os


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, transforms

from architectures import arch_1, arch_2, arch_3
from train import train, test

def main():

    flag = int(input())
    model = None
    
    if flag == 3:
        tr_list_transforms = [transforms.RandomRotation((-7.0, 7.0), fill=(1,)),transforms.ToTensor(),transforms.Normalize((0.1307,), (0.3081,))]

    else:
        tr_list_transforms = [transforms.ToTensor(),transforms.Normalize((0.1307,), (0.3081,))]

    train_transforms = transforms.Compose(tr_list_transforms)
    # Test Phase transformations
    test_transforms = transforms.Compose([
                                        #  transforms.Resize((28, 28)),
                                        #  transforms.ColorJitter(brightness=0.10, contrast=0.1, saturation=0.10, hue=0.1),
                                        transforms.ToTensor(),
                                        transforms.Normalize((0.1307,), (0.3081,))
                                        ])

    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=train_transforms)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=test_transforms)

    SEED = 1


    # CUDA?
    cuda = torch.cuda.is_available()
    print("CUDA Available?", cuda)

    # For reproducibility
    torch.manual_seed(SEED)

    if cuda:
        torch.cuda.manual_seed(SEED)

    # dataloader arguments - something you'll fetch these from cmdprmt
    dataloader_args = dict(shuffle=True, batch_size=128, num_workers=4, pin_memory=True) if cuda else dict(shuffle=True, batch_size=64)

    # train dataloader
    train_loader = torch.utils.data.DataLoader(train_dataset, **dataloader_args)

    # test dataloader
    test_loader = torch.utils.data.DataLoader(test_dataset, **dataloader_args)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(device)

    if flag == 3:
        model =  arch_3.CNN(num_classes=10).to(device)
    
    elif flag == 1:
        model = arch_1.CNN(num_classes=10).to(device)
    
    elif flag == 2:
        model = arch_2.CNN(num_classes=10).to(device)

    else:
        raise("Flag can be any one of 1,2 or 3. Nothing else") 


    if model is None:
        raise("Model can never be None. Load some architecture to train")

    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    if flag == 3:
        scheduler = StepLR(optimizer, step_size=6, gamma=0.1)


    EPOCHS = 20
    for epoch in range(EPOCHS):
        print("EPOCH:", epoch, type(train_loader))
        train(model, device, train_loader, optimizer, epoch)
        if flag == 3:
            scheduler.step()
        test(model, device, test_loader)



if __name__ == "__main__":
    main()