import os

import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader


NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TRANSFORM = transforms.Compose([transforms.ToTensor(), NORMALIZE])


def get_tinet_test(args):
    """Test loader only - skips building the train and val splits."""
    test_dataset = torchvision.datasets.ImageFolder(
        os.path.join(args.data, 'test'), transform=EVAL_TRANSFORM)

    return DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=args.pin_memory,
                      persistent_workers=args.workers > 0)


def get_tinet(args, transform_train: bool = True):
    """Tiny-ImageNet-200 loaders from a root with train/, val/ and test/ subfolders.

    transform_train selects the augmented training pipeline and shuffling; set
    it to False to iterate the training split deterministically under the
    evaluation transform.
    """
    data_dir = args.data  # original images come in shapes of [3, 64, 64]
    train_dir = os.path.join(data_dir, 'train')
    valid_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    eval_transform = EVAL_TRANSFORM
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        NORMALIZE,
    ]) if transform_train else eval_transform

    train_dataset = torchvision.datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = torchvision.datasets.ImageFolder(valid_dir, transform=eval_transform)
    test_dataset = torchvision.datasets.ImageFolder(test_dir, transform=eval_transform)

    dataset_labels = train_dataset.classes
    num_classes = len(dataset_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=transform_train,
                              num_workers=args.workers, pin_memory=args.pin_memory,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=args.pin_memory,
                            persistent_workers=args.workers > 0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=args.pin_memory,
                             persistent_workers=args.workers > 0)

    return train_loader, val_loader, test_loader, num_classes, dataset_labels
