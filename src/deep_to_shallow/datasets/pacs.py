import os

import numpy as np
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import ImageFile

from .dataset_utils import TransformsWrapper

DOMAINS = ['PACS/cartoon', 'PACS/art_painting', 'PACS/photo', 'PACS/sketch']
SPLIT_SEED = 43


def get_pacs(args, transform_train: bool = True):
    """PACS loaders: the four domains are concatenated and split 80/10/10.

    The split is drawn from a dedicated RandomState seeded with SPLIT_SEED, so
    it stays reproducible without resetting the global numpy RNG.
    """
    data_path = args.data
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # Randomly cropping the images
        transforms.RandomHorizontalFlip(),  # Randomly apply horizontal flipping
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.4),  # Random color jittering
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    domain_datasets = [torchvision.datasets.ImageFolder(os.path.join(data_path, domain))
                       for domain in DOMAINS]
    dataset = torch.utils.data.ConcatDataset(domain_datasets)

    indices = np.arange(len(dataset))
    np.random.RandomState(SPLIT_SEED).shuffle(indices)

    train_split = int(0.8 * len(dataset))       # 80% for training
    val_test_split = int(0.9 * len(dataset))    # 10% for validation, 10% for testing
    train_indices = indices[:train_split]
    val_indices = indices[train_split:val_test_split]
    test_indices = indices[val_test_split:]

    train_dataset = TransformsWrapper(
        dataset=torch.utils.data.Subset(dataset, train_indices),
        transforms=train_transforms if transform_train else test_transforms)
    val_dataset = TransformsWrapper(
        dataset=torch.utils.data.Subset(dataset, val_indices), transforms=test_transforms)
    test_dataset = TransformsWrapper(
        dataset=torch.utils.data.Subset(dataset, test_indices), transforms=test_transforms)

    dataset_labels = domain_datasets[0].classes
    num_classes = len(dataset_labels)

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=transform_train,
                                  num_workers=args.workers, pin_memory=args.pin_memory,
                                  persistent_workers=args.workers > 0)
    valid_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.workers, pin_memory=args.pin_memory,
                                  persistent_workers=args.workers > 0)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.workers, pin_memory=args.pin_memory,
                                 persistent_workers=args.workers > 0)

    return train_dataloader, valid_dataloader, test_dataloader, num_classes, dataset_labels
