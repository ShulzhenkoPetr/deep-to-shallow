import torch
import torchvision
from torchvision import datasets, transforms
import os
import numpy as np
from PIL import ImageFile

def get_tinet(args, get_train_sampler = False, transform_train = True):

    DATA_DIR = args.data # Original images come in shapes of [3,64,64]
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VALID_DIR = os.path.join(DATA_DIR, 'val')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    # Define transformation sequence for image pre-processing
    transform_train = transforms.Compose([
                                        transforms.RandomHorizontalFlip(),
                                        transforms.ToTensor(),
                                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    transform_val = transforms.Compose([
                                        transforms.ToTensor(),
                                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    transform_test = transforms.Compose([
                                        transforms.ToTensor(),
                                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    train_dataset = torchvision.datasets.ImageFolder(TRAIN_DIR, transform=transform_train)
    train_loader = torch.utils.data.DataLoader(train_dataset,
                            batch_size=args.batch_size,
                            shuffle=True,
                            num_workers=12,
                            pin_memory=args.pin_memory)
    val_dataset = torchvision.datasets.ImageFolder(VALID_DIR, transform=transform_val)
    val_loader = torch.utils.data.DataLoader(val_dataset,
                            batch_size=args.batch_size,
                            shuffle=False,
                            num_workers=12,
                            pin_memory=args.pin_memory)
    test_dataset = torchvision.datasets.ImageFolder(TEST_DIR, transform=transform_test)
    test_loader = torch.utils.data.DataLoader(test_dataset,
                            batch_size=args.batch_size,
                            shuffle=False,
                            num_workers=12,
                            pin_memory=args.pin_memory)

    return train_loader, val_loader, test_loader