"""VGG, following torchvision's layout (BSD 3-Clause) - see NOTICE."""
import torch.nn as nn

class ConvModule(nn.Module):
    """A single convolutional module in a VGG network."""

    def __init__(self, in_filters, out_filters):
        super(ConvModule, self).__init__()
        self.conv = nn.Conv2d(in_filters, out_filters, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_filters)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class VGG(nn.Module):
    # def __init__(self, plan, initializer, outputs=10):
    def __init__(self, plan, outputs, args):
        super(VGG, self).__init__()

        layers = []
        filters = 3

        for spec in plan:
            if spec == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.append(ConvModule(filters, spec))
                filters = spec

        self.layers = nn.Sequential(*layers)
        # self.fc = nn.Linear(512, outputs)
        if args.dataset == "PACS" or args.dataset =="VLCS":
            self.fc = nn.Linear(25088, outputs)
        elif args.dataset == "CIFAR-10":
            self.fc = nn.Linear(512, outputs)
        # self.criterion = nn.CrossEntropyLoss()

        # self.apply(initializer)

    def forward(self, x):
        x = self.layers(x)
        x = nn.AvgPool2d(2)(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x