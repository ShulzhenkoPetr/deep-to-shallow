"""CIFAR-10 loaders.

The official train split is divided into train/val. The split is taken over
*indices* and each subset is then given its own transform, so the validation
set is never augmented - otherwise ``monitor_metric`` would select checkpoints
on a randomly cropped, randomly flipped metric, and reported validation
accuracy would sit systematically below the clean value.
"""
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Subset, random_split

from .dataset_utils import TransformsWrapper

NORMALIZE = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    NORMALIZE,
])

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, 4),
    transforms.ToTensor(),
    NORMALIZE,
])


def get_cifar10(args, size_train_set: float = 0.9, transform_train: bool = True):
    """CIFAR-10 loaders; the train split is divided into train/val by size_train_set."""
    # transform=None so the split is taken over raw PIL images and each subset
    # can be given its own pipeline below
    base_dataset = torchvision.datasets.CIFAR10(
        root=args.data, train=True, transform=None, download=True)

    train_size = int(size_train_set * len(base_dataset))
    val_size = len(base_dataset) - train_size
    train_indices, val_indices = random_split(range(len(base_dataset)), [train_size, val_size])

    train_dataset = TransformsWrapper(
        dataset=Subset(base_dataset, list(train_indices)),
        transforms=TRAIN_TRANSFORM if transform_train else EVAL_TRANSFORM)
    val_dataset = TransformsWrapper(
        dataset=Subset(base_dataset, list(val_indices)), transforms=EVAL_TRANSFORM)

    test_dataset = torchvision.datasets.CIFAR10(
        root=args.data, train=False, transform=EVAL_TRANSFORM, download=True)

    dataset_labels = test_dataset.classes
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


def get_cifar10_test(args):
    """Test loader only - skips building and splitting the training set."""
    test_dataset = torchvision.datasets.CIFAR10(
        root=args.data, train=False, transform=EVAL_TRANSFORM, download=True)

    return DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=args.pin_memory,
                      persistent_workers=args.workers > 0)
