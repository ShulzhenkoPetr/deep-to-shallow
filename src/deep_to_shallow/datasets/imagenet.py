import os

import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Subset, random_split

from .dataset_utils import TransformsWrapper


def _eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_imagenet_test(args):
    """Test loader only - skips scanning and splitting the training set."""
    test_dataset = torchvision.datasets.ImageFolder(
        os.path.join(args.data, 'val'), transform=_eval_transform())

    return DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=args.pin_memory,
                      persistent_workers=args.workers > 0)


def get_imagenet(args, size_train_set: float = 0.9, transform_train: bool = True):
    """Loads ImageNet-1k from an ImageFolder-style directory (root/train, root/val).

    Mirrors get_cifar10's contract: the official train split is further divided
    into train/val (size_train_set controls the train fraction), and the official
    val split is used as the held-out test set, matching how the paper reports
    ImageNet-1k accuracy on the 50k-image validation set (subsection 4.1).

    As with CIFAR-10, the split is taken over indices and each subset gets its
    own transform, so the validation subset is evaluated without augmentation.
    """

    train_dir = os.path.join(args.data, 'train')
    val_dir = os.path.join(args.data, 'val')

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    eval_transform = _eval_transform()
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ]) if transform_train else eval_transform

    # transform=None so the split is taken over the undecorated images
    base_dataset = torchvision.datasets.ImageFolder(train_dir, transform=None)
    train_size = int(size_train_set * len(base_dataset))
    val_size = len(base_dataset) - train_size
    train_indices, val_indices = random_split(range(len(base_dataset)), [train_size, val_size])

    train_dataset = TransformsWrapper(
        dataset=Subset(base_dataset, list(train_indices)), transforms=train_transform)
    val_dataset = TransformsWrapper(
        dataset=Subset(base_dataset, list(val_indices)), transforms=eval_transform)

    test_dataset = torchvision.datasets.ImageFolder(val_dir, transform=eval_transform)

    dataset_labels = base_dataset.classes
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
