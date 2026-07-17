import torch
from torch import nn
from torch.profiler import profile, ProfilerActivity
import time
import gc
# Model Variants
from averages import AverageMeter, accuracy
from statistics import mean, stdev
import argparse
from torchvision.models.resnet import BasicBlock
from torchvision.models.resnet import ResNet
from tqdm import tqdm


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
    
def arg_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--step', type=int, default=0, help='iteration step')
    config = parser.parse_args()
    return config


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

CHANNELS = 3

def evaluate_memory(path, input, device):
    with torch.inference_mode():
        with profile(activities=[ProfilerActivity.CPU],profile_memory=True, record_shapes=True) as prof:
            model = torch.load(path, map_location=torch.device(device))
            out = model(input)

        time.sleep(3)
        for item in prof.key_averages():
            if item.key == '[memory]':
                usage = item.cuda_memory_usage if device != 'cpu' else item.cpu_memory_usage
                return usage

        # f = open(f"{model_type}_memory_{input.shape[-1]}.txt", "a")
        # # f = open(f"Memory_test.txt", "a")
        # f.write(prof.key_averages().table())
        # f.close()
            
def evaluate_speed(model, input):
    times = []
    with torch.inference_mode():
        for _ in range(110):
            start_time = time.time()
            
            _ = model(input)

            times.append(time.time()-start_time)
        
    # TODO remove first 10 times from times list
    return mean(times[10:]), stdev(times[10:])

def evaluate_flops(model, input):
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                # torch.profiler.ProfilerActivity.CUDA,
            ],
            with_flops=True) as prof:

            out = model(input)

        fw_flops = sum([int(evt.flops) for evt in prof.events()]) 

    return fw_flops/(10**6)

def evaluate_accuracy(model, data_loader, device):
    model.eval()
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

   
    # pbar = tqdm(data_loader, desc=f"Testing")
    with torch.no_grad():
        # for batch, (images, target) in enumerate(pbar):
        for images, target in data_loader:
            images, target = images.to(device), target.to(device)
            output = model(images).detach()

            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))
            # del output
            del images
            del target
            # gc.collect()
            torch.cuda.empty_cache()

    return top1.avg, top5.avg