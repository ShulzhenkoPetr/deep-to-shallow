"""Randomly generated images, for the smoke config and for tests.

Nothing here is learnable - the labels are random. It exists so that
``kd_train.py --config-name smoke`` exercises the whole pipeline (build the
Shrunk model, train, validate, checkpoint, compare against the Reference)
without a real checkpoint, a real dataset, or a network connection.
"""
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader


def _fake(num_samples: int, image_size, num_classes: int, seed: int):
    return torchvision.datasets.FakeData(
        size=num_samples,
        image_size=image_size,
        num_classes=num_classes,
        transform=transforms.ToTensor(),
        random_offset=seed,
    )


def get_fake(args, size_train_set: float = 0.9, transform_train: bool = True):
    """Train/val/test loaders over generated noise."""
    image_size = (3, getattr(args, 'fake_image_size', 32), getattr(args, 'fake_image_size', 32))
    num_classes = getattr(args, 'fake_num_classes', 10)
    num_samples = getattr(args, 'fake_num_samples', 64)

    train_samples = max(1, int(size_train_set * num_samples))
    val_samples = max(1, num_samples - train_samples)

    train_dataset = _fake(train_samples, image_size, num_classes, seed=0)
    val_dataset = _fake(val_samples, image_size, num_classes, seed=1)
    test_dataset = _fake(val_samples, image_size, num_classes, seed=2)

    def loader(dataset, shuffle):
        return DataLoader(
            dataset, batch_size=args.batch_size, shuffle=shuffle,
            num_workers=args.workers, pin_memory=args.pin_memory,
            persistent_workers=args.workers > 0)

    # there is no augmentation to switch off on generated noise, so
    # transform_train only decides whether the training split is shuffled -
    # matching what the real loaders do with the same argument
    return (loader(train_dataset, transform_train),
            loader(val_dataset, False),
            loader(test_dataset, False),
            num_classes,
            list(range(num_classes)))
