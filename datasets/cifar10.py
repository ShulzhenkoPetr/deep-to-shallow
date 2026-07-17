import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data.sampler import SubsetRandomSampler
from torch.utils.data import DataLoader

from datasets.utils import MapDataset, split_dataset

# STANDARD PREPROCESSING:

# def get_cifar10_test(args):
#     mean = [0.485, 0.456, 0.406]
#     std = [0.229, 0.224, 0.225]
#     input_height = 64
#     input_width = 64

#     transform_no_augs = transforms.Compose([
#             transforms.Resize((input_height, input_width)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std)
#         ])
    
#     test_transform = transform_no_augs
#     test = datasets.CIFAR10(root=args.data + "/CIFAR10/raw/",
#                             train=False,
#                             transform=test_transform,
#                             download=True
#     )
#     test_sampler = None
#     test_dataloader = DataLoader(test, batch_size=args.batch_size, 
#                                     shuffle=False,
#                                     num_workers=args.workers, pin_memory=True, 
#                                     sampler=test_sampler,
#                                     persistent_workers=args.workers > 0
#                                  )
#     return test_dataloader


# def get_cifar10(args, valid_size = 0, get_train_sampler = False, transform_train = True):
#     mean = [0.485, 0.456, 0.406]
#     std = [0.229, 0.224, 0.225]
#     input_height = 64
#     input_width = 64

#     transform_augs = transforms.Compose([
#             transforms.Resize((input_height, input_width)),
#             transforms.RandomHorizontalFlip(p=0.5),
#             transforms.ColorJitter(brightness=0.25, contrast=(0.2, 1.8), saturation=0, hue=0),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std)
#         ])
#     transform_no_augs = transforms.Compose([
#             transforms.Resize((input_height, input_width)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std)
#         ])
    
#     if transform_train:
#         train_transform = transform_augs
#     else:
#         train_transform = transform_no_augs

#     test_transform = transform_no_augs

    
#     dataset = datasets.CIFAR10(root=args.data + "/CIFAR10/raw/",
#                                 train=True,
#                                 transform=train_transform,
#                                 download=True)
    
#     dataset_labels = dataset.classes
#     num_classes = len(dataset.classes)
    

#     valid_dataset = None
#     train_sampler = None
#     valid_sampler = None
#     if valid_size > 0:
#         valid_dataset = datasets.CIFAR10(root=args.data + "/CIFAR10/raw/",
#                                 train=True,
#                                 transform=transform_no_augs,
#                                 download=True)
#         num_train = len(dataset)
#         indices = list(range(num_train))
#         split = int(np.floor(valid_size * num_train))

#         np.random.seed(42)
#         np.random.shuffle(indices)

#         train_idx, valid_idx = indices[split:], indices[:split]
#         train_sampler = SubsetRandomSampler(train_idx)
#         valid_sampler = SubsetRandomSampler(valid_idx) 
#     else:
#         dataset, valid_dataset = split_dataset(dataset, 0.0, 42) 

#     train_dataloader = DataLoader(dataset, batch_size=args.batch_size, 
#                                     shuffle=(train_sampler is None and transform_train),
#                                     num_workers=args.workers, pin_memory=True, 
#                                     sampler=train_sampler,
#                                     persistent_workers=args.workers > 0
#                                 )

#     valid_dataloader = DataLoader(valid_dataset, batch_size=args.batch_size, 
#                                     shuffle=False,
#                                     num_workers=args.workers, pin_memory=True, 
#                                     sampler=valid_sampler,
#                                     persistent_workers=args.workers > 0
#                                 )
    

#     test = datasets.CIFAR10(root=args.data + "/CIFAR10/raw/",
#                             train=False,
#                             transform=test_transform,
#                             download=True)
#     test_sampler = None
#     # if args.distributed:
#     #     test_sampler = torch.utils.data.distributed.DistributedSampler(test)

#     test_dataloader = DataLoader(test, batch_size=args.batch_size, 
#                                     shuffle=False,
#                                     num_workers=args.workers, pin_memory=True, 
#                                     sampler=test_sampler,
#                                     persistent_workers=args.workers > 0
#                                  )
    
#     if(get_train_sampler):
#         return train_dataloader, valid_dataloader, test_dataloader, train_sampler, num_classes, dataset_labels
    
#     return train_dataloader, valid_dataloader, test_dataloader, num_classes, dataset_labels



# RIGHT PREPROCESSING FOR PRE-TRAINED MODELS :

def get_cifar10(args, size_train_set = 0.9, get_train_sampler = False, transform_train = True):
    
    transform = transforms.Compose([transforms.RandomHorizontalFlip(),
                                        transforms.RandomCrop(32,4),
                                        transforms.ToTensor(),
                                        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    train_dataset = torchvision.datasets.CIFAR10(root=args.data,
                                                train=True, 
                                                transform=transform,
                                                download=True)
    train_size = int(size_train_set * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    test_dataset = torchvision.datasets.CIFAR10(root=args.data,
                                                train=False, 
                                                transform=transforms.Compose([
                                                    transforms.ToTensor(),
                                                    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
                                                ]),
                                                download=True)
    dataset_labels = test_dataset.classes
    num_classes = len(test_dataset.classes)
    
    train_sampler = None
    validation_sampler = None
    test_sampler = None
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
        validation_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=True)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None and transform_train),
                                                   num_workers=args.workers, pin_memory=True, sampler=train_sampler,
                                                   persistent_workers=args.workers > 0)
    valid_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                                   num_workers=args.workers, pin_memory=True, sampler=validation_sampler,
                                                   persistent_workers=args.workers > 0)
    
    if args.distributed:
        test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                                  num_workers=args.workers, pin_memory=True, sampler=test_sampler,
                                                  persistent_workers=args.workers > 0)
    
    if(get_train_sampler):
        return train_dataloader, valid_dataloader, test_dataloader, train_sampler, num_classes, dataset_labels
    
    return train_dataloader, valid_dataloader, test_dataloader, num_classes, dataset_labels


def get_cifar10_test(args):
    
    test_dataset = torchvision.datasets.CIFAR10(root=args.data,
                                                train=False, 
                                                transform=transforms.Compose([
                                                    transforms.ToTensor(),
                                                    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
                                                ]),
                                                download=True)
    
    test_sampler = None
    test_dataloader = DataLoader(test_dataset, 
                                batch_size=args.batch_size, shuffle=False,
                                num_workers=args.workers, pin_memory=True, 
                                sampler=test_sampler,
                                persistent_workers=args.workers > 0)

    return test_dataloader





if __name__ == '__main__':
    from opt import get_args_parser

    args = get_args_parser().parse_args()

    args.batch_size = 64
    args.data = '/home/ids/gspadaro/data/dataset'
    args.workers = 4
    args.mixup_alpha = 0.0
    args.cutmix_alpha = 0.0
    args.use_v2 = False
    args.distributed = False 


    train_loader, valid_loader, test_loader, train_sampler, num_classes, dataset_labels = get_cifar10(args,0.0, get_train_sampler=True)

    print(f'train_dataloader: {len(train_loader)}')
    print(f'valid_dataloader: {len(valid_loader)}')
    print(f'test_dataloader: {len(test_loader)}')
    print(f'Num classes {num_classes}')