import torch
import torchvision
from torchvision import datasets, transforms
import os
import numpy as np
from PIL import ImageFile

from .dataset_utils import TransformsWrapper

def get_vlcs(args):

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
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    datasets = [torchvision.datasets.ImageFolder(os.path.join(data_path, domain))
                    for domain in ['VOC2007', 'SUN09', 'LabelMe', 'Caltech101']]
    dataset = torch.utils.data.ConcatDataset(datasets)
    
    indices = np.arange(len(dataset))
    np.random.seed(43)
    np.random.shuffle(indices)
    train_split = int(0.8 * len(dataset))  # 80% for training
    val_test_split = int(0.9 * len(dataset))  # 10% for validation, 10% for testing
    train_indices = indices[:train_split]
    val_indices = indices[train_split:val_test_split]
    test_indices = indices[val_test_split:]

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)

    train_dataset = TransformsWrapper(dataset=train_dataset, transforms=train_transforms)
    val_dataset = TransformsWrapper(dataset=val_dataset, transforms=test_transforms)
    test_dataset = TransformsWrapper(dataset=test_dataset, transforms=test_transforms)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    num_classes = len(dataset.datasets[0].classes)

    return train_loader, val_loader, test_loader