"""Model surgery helpers, derived from torchvision's ResNet implementation.

Vendored from https://github.com/pytorch/vision (BSD-3-Clause) - see NOTICE.
"""
from torch import nn

from torchvision.models.resnet import BasicBlock
from torchvision.models.resnet import ResNet


class BasicBlock_fused(BasicBlock):
    def __init__(self, conv, inplanes, planes, stride, *args, **kwargs):
        super(BasicBlock_fused, self).__init__(inplanes, planes, stride, *args, **kwargs)
        self.conv = conv
        
        self.relu2 = nn.ReLU(inplace=True)
        delattr(self, 'relu')
        delattr(self, 'conv1')
        delattr(self, 'conv2')
        delattr(self, 'bn1')
        delattr(self, 'bn2')
        
    def forward(self, x):
        identity = x
        out = self.conv(x)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu2(out)
        return out

class Hook():
    def __init__(self, module, backward=False):
        if backward==False:
            self.hook = module.register_forward_hook(self.hook_fn)
        else:
            self.hook = module.register_backward_hook(self.hook_fn)
    def hook_fn(self, module, input, output):
        # self.output = output
        self.output = input[0]
    def close(self):
        self.hook.remove()

        
class BasicBlock_new(BasicBlock):
    def __init__(self, *args, **kwargs):
        super(BasicBlock_new, self).__init__(*args, **kwargs)
        self.relu1 = nn.ReLU(inplace=True)
        self.relu2 = nn.ReLU(inplace=True)
        delattr(self, 'relu')
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu2(out)
        return out
    

class ResNet_new(ResNet):
    def __init__(self, *args, **kwargs):
        super(ResNet_new, self).__init__(*args, **kwargs)
    def _replace_module(self, name, module):
        modules = name.split('.')
        curr_mod = self
        for mod_name in modules[:-1]:
            curr_mod = getattr(curr_mod, mod_name)
        setattr(curr_mod, modules[-1], module)


class ModifiedBasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(ModifiedBasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)  # stride changed to 1
        self.bn2 = nn.BatchNorm2d(planes)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2)  # new average pool layer
        self.downsample = downsample
        self.stride = stride
        self.relu2 = nn.ReLU(inplace=False)
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.avgpool(out)  # applying avgpool after conv2
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu2(out)
        return out
