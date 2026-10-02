"""Dataset dispatch.

One place that maps ``config.dataset_name`` onto the per-dataset loader
functions, so callers don't each carry their own if/elif chain. The individual
loaders have different signatures and return arities; get_dataloaders
normalises them onto a single DataLoaders result.
"""
from dataclasses import dataclass
from typing import List

from torch.utils.data import DataLoader

from deep_to_shallow.datasets.cifar10 import get_cifar10, get_cifar10_test
from deep_to_shallow.datasets.fake import get_fake
from deep_to_shallow.datasets.imagenet import get_imagenet, get_imagenet_test
from deep_to_shallow.datasets.pacs import get_pacs
from deep_to_shallow.datasets.tinet import get_tinet, get_tinet_test
from deep_to_shallow.datasets.vlcs import get_vlcs

# FAKE is generated noise - the smoke config and the tests use it so the
# pipeline can be exercised without a dataset on disk
DATASET_NAMES = ('CIFAR', 'PACS', 'TINET', 'VLCS', 'IMAGENET', 'FAKE')


@dataclass
class DataLoaders:
    """Train/val/test loaders plus the dataset's label metadata."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    num_classes: int
    labels: List


def _unknown(dataset_name):
    return NotImplementedError(
        f"unknown dataset_name {dataset_name!r}; expected one of {', '.join(DATASET_NAMES)}")


def get_dataloaders(config, size_train_set: float = 0.9, transform_train: bool = True) -> DataLoaders:
    """Train, validation and test loaders for ``config.dataset_name``."""
    name = config.dataset_name

    if name == 'CIFAR':
        loaders = get_cifar10(config, size_train_set=size_train_set, transform_train=transform_train)
    elif name == 'FAKE':
        loaders = get_fake(config, size_train_set=size_train_set, transform_train=transform_train)
    elif name == 'IMAGENET':
        loaders = get_imagenet(config, size_train_set=size_train_set, transform_train=transform_train)
    elif name == 'PACS':
        loaders = get_pacs(config, transform_train=transform_train)
    elif name == 'TINET':
        loaders = get_tinet(config, transform_train=transform_train)
    elif name == 'VLCS':
        loaders = get_vlcs(config, transform_train=transform_train)
    else:
        raise _unknown(name)

    return DataLoaders(*loaders)


def get_test_dataloader(config, transform_train: bool = True) -> DataLoader:
    """Test loader only, without building the training split where possible.

    ``compare_reference_and_shrunk`` calls this twice per run. Reaching the test
    loader through ``get_dataloaders`` meant scanning and 90/10-splitting the
    whole training set each time - two full ImageNet ``ImageFolder`` walks per
    run, discarded immediately.

    ImageNet and Tiny-ImageNet keep their test data in a directory of their own,
    so they get a direct path like CIFAR-10's. PACS and VLCS draw train/val/test
    from one shuffled concatenation of the four domains, so the split genuinely
    has to be recomputed to know which images are the test ones.
    """
    name = config.dataset_name

    if name == 'CIFAR':
        return get_cifar10_test(config)
    if name == 'IMAGENET':
        return get_imagenet_test(config)
    if name == 'TINET':
        return get_tinet_test(config)
    if name not in DATASET_NAMES:
        raise _unknown(name)

    return get_dataloaders(config, transform_train=transform_train).test
