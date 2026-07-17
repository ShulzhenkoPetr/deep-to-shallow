
import torch
from torch.utils.data import Dataset

class TransformsWrapper(Dataset):

    def __init__(self, dataset, transforms):
        super().__init__()
        self.dataset = dataset
        self.transforms = transforms

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.transforms is not None:
            image = self.transforms(image)
        return image, label 