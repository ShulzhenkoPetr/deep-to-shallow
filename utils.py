from typing import List, Tuple, Dict, Callable
from types import SimpleNamespace
import os
import yaml
import copy
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.functional import softmax
import torch.nn.functional as F

from omegaconf import OmegaConf, DictConfig, ListConfig

from datasets.cifar10 import get_cifar10_test
from datasets.pacs import get_pacs
from datasets.tinet import get_tinet
from datasets.vlcs import get_vlcs


## Hook function to store the inputs of a given module
class SaveInput:
    def __init__(self):
        self.inputs = []

    def __call__(self, module, module_in, module_out):
        self.inputs.append(module_in)

    def clear(self):
        self.inputs = []

## Function calculating the entropy for a given layer
def get_entropy_layer(x, bool, model_class_name):
    
    x_positive = x>=torch.tensor(0)
    x_positive_on_mini_batch = torch.sum(x_positive, dim=0)

    x_negative = x<torch.tensor(0)
    x_negative_on_mini_batch = torch.sum(x_negative, dim=0)

    proba_plus = x_positive_on_mini_batch/x_positive.shape[0]
    proba_minus = x_negative_on_mini_batch/x_negative.shape[0]

    if bool:
        ## The tensors are not stored in the same way between Swin and the others.
        if  model_class_name == "SwinTransformer":
            while len(proba_plus.shape) > 1:
                proba_plus = torch.mean(proba_plus,dim=0)
                proba_minus = torch.mean(proba_minus,dim=0)
        else:
            while len(proba_plus.shape) > 1:
                proba_plus = torch.mean(proba_plus,dim=1)
                proba_minus = torch.mean(proba_minus,dim=1)

    ## Shape : [Number of Neurons]
    entropy = -proba_plus*torch.log2(torch.clamp(proba_plus, min=1e-10))-proba_minus*torch.log2(torch.clamp(proba_minus, min=1e-10))
    
    return(entropy)


def load_config(config_path: str):
    """Reads a YAML config and returns the content as a dict."""
    try:
        with open(config_path, 'r') as file:
            data = yaml.safe_load(file)
            dot_dict = SimpleNamespace(**data)
            return dot_dict
    except FileNotFoundError:
        print(f"Error: The file '{config_path}' was not found.")
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, logger):
        self.name = name
        self.logger = logger
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count

    def log_average(self, epoch: int = None):
        self.logger.log({self.name: self.avg}) #, step=epoch, commit=True


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def check_diff(output: torch.Tensor, target: torch.Tensor) -> float:
    with torch.no_grad():
        diff = torch.mean(torch.max(torch.abs(output-target), dim=0).values) 

    return diff


def set_seed(seed: int = 42):
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def freeze_model(model: nn.Module) -> None:
    '''Freezes all layes in the model'''
    for param in model.parameters():
        param.requires_grad = False


def find_identity_block(base_model: nn.Module) -> List[Tuple[int, int]]:
    layer_list = []
    for name, module in base_model.named_modules():
        if isinstance(module, nn.Identity):
            # e.g. layer2.1.relu1
            layer_list.append((int(name.split('.')[0][-1]), int(name.split('.')[1])))
    return layer_list
    

def select_blocks(base_model: nn.Module, layer_nbr: int, block_nbr: int) -> List[Tuple]:
    ''' Receives a trained model and returns [(conv, bn)] 
    from the corresponding layer (layer_nbr) and block (block_nbr)'''
    block = getattr(base_model, f'layer{layer_nbr}')[block_nbr]
    num_convs = sum(1 for layer in block.modules() if isinstance(layer, nn.Conv2d))

    layer_pairs = []
    for i in range(1, num_convs + 1):
        if hasattr(block, f'conv{i}') and hasattr(block, f'bn{i}'):
            layer_pairs.append((getattr(block, f'conv{i}'), getattr(block, f'bn{i}')))
    
    return layer_pairs


def acc_fn(preds, targets):
    return torch.sum(preds == targets) / preds.shape[0]

def acc_fn_from_logits(preds, targets):
    if targets.ndim == 2 and targets.shape[-1] > 1:
        targets = targets.argmax(dim=1)
    preds = softmax(preds, dim=1).argmax(dim=1)

    return acc_fn(preds, targets)


def get_test_scores(base_model, distilled_model, config, device, logger) -> None:

    base_model.eval()
    distilled_model.eval()
    if config.dataset_name == 'CIFAR':
        test_dataloader = get_cifar10_test(config)
    elif config.dataset_name == 'PACS':
        test_dataloader = get_pacs(config,get_train_sampler=False, transform_train=True)[2]
    elif config.dataset_name == 'TINET':
        test_dataloader = get_tinet(config, get_train_sampler=False, transform_train=True)[2]
    elif config.dataset_name == 'VLCS':
        test_dataloader = get_vlcs(config)[2]
    else:
        raise NotImplementedError('No such dataset')
    
    base_meter = AverageMeter(name=f'test/avg_base_accuracy', logger=logger)
    dist_meter = AverageMeter(name=f'test/avg_dist_accuracy', logger=logger) 
    diff_meter = AverageMeter(name=f'test/avg_difference_preds_accuracy', logger=logger) 

    with torch.no_grad():
        for imgs, targets in test_dataloader:
            imgs = imgs.to(device, non_blocking=config.pin_memory)
            targets = targets.to(device, non_blocking=config.pin_memory)

            base_preds = base_model(imgs)
            base_preds = softmax(base_preds, dim=1).argmax(dim=1)

            dist_preds = distilled_model(imgs)
            dist_preds = softmax(dist_preds, dim=1).argmax(dim=1)

            base_acc = acc_fn(base_preds, targets)
            dist_acc = acc_fn(dist_preds, targets)
            diff_predictions_acc = acc_fn(dist_preds, base_preds)

            base_meter.update(base_acc, n=imgs.shape[0])
            dist_meter.update(dist_acc, n=imgs.shape[0])
            diff_meter.update(diff_predictions_acc, n=imgs.shape[0])

    base_meter.log_average()
    dist_meter.log_average()
    diff_meter.log_average()



class ModelCheckpoint:

    def __init__(self, 
                 monitor: str, 
                 student_layers_blocks: Tuple[List], 
                 output_path: str, 
                 top_k: int = 1,
                 mode:str = 'max',
                 config: SimpleNamespace = None) -> None:
        self.monitor = monitor
        self.top_k = top_k
        if mode != 'max' and mode != 'min':
            raise NotImplementedError
        self.mode = mode

        self.student_layers_blocks = student_layers_blocks
        if not output_path.endswith('/'):
            output_path += '/'
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        self.output_path = output_path

        self.config = config

        self.ckpt_dict = {}

    def update(self, metrics_dict, model, epoch):
        metric_value = metrics_dict[self.monitor]

        if len(self.ckpt_dict) < self.top_k or (
            (self.mode == 'max' and metric_value > min(self.ckpt_dict.keys())) or 
            (self.mode == 'min' and metric_value < max(self.ckpt_dict.keys()))
        ):
            if len(self.ckpt_dict) >= self.top_k and self.mode == 'max':
                del self.ckpt_dict[min(self.ckpt_dict.keys())]

            if len(self.ckpt_dict) >= self.top_k and self.mode == 'min':
                del self.ckpt_dict[max(self.ckpt_dict.keys())]

            if self.student_layers_blocks is not None:
                ws = []
                for layer_i, block_i in zip(self.student_layers_blocks[0], self.student_layers_blocks[1]):
                    student_block = getattr(model, f'layer{layer_i}')[block_i]
                    ws.append(copy.deepcopy(student_block.state_dict()))
            else:
                student_block = model
                ws = copy.deepcopy(student_block.state_dict())
            self.ckpt_dict[metric_value] = (ws, epoch)

    def save(self):
        for d in self.ckpt_dict.values():
            torch.save(d[0], f'{self.output_path}checkpoint_epoch_{d[1]}.pth')
        
        if self.config is not None:
            if isinstance(self.config, (DictConfig, ListConfig)):
                OmegaConf.save(self.config, f'{self.output_path}config.yaml')
            else:
                config_dict = vars(self.config)
                with open(f'{self.output_path}config.yaml', 'w') as f:
                    yaml.dump(config_dict, f, default_flow_style=False)


def mean_of_top_k(scores: List, k: int = 5, mode: str = 'max') -> float:
    is_reversed = mode == 'max'
    top_k_scores = sorted(scores, reverse=is_reversed)[:k]
    
    return sum(top_k_scores) / len(top_k_scores)


def upload_checkpoint(model, config):
    saving_path = config.saving_path if config.saving_path.endswith('/') else config.saving_path + '/'
    saving_path = saving_path + f'{config.dataset_name}/{config.exp_name}/'
    files = os.listdir(saving_path)
    files = [f for f in files if f.endswith('.pth')]
    files = [int(f.split('.')[0].split('_')[-1]) for f in files]
    max_epoch = max(files)
    ckpt_path = saving_path + f'checkpoint_epoch_{max_epoch}.pth'

    checkpoint_w = torch.load(ckpt_path)

    layer_nbr = config.layer_nbr[0]
    block_nbr = config.block_nbr[0]
    layer_to_replace = getattr(model, f'layer{layer_nbr}')
    checkpoint_w = checkpoint_w[0]
    layer_to_replace[block_nbr].load_state_dict(checkpoint_w)

    return model


class CompoundCELoss(nn.Module):
    def __init__(self, kd_ce_w: float, gt_ce_w: float) -> None:
        super().__init__()

        self.kd_ce_w = kd_ce_w
        self.gt_ce_w = gt_ce_w

        self.ce_loss_fn = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, preds, targets, gt_classes):
        return self.kd_ce_w * self.ce_loss_fn(preds, targets) + self.gt_ce_w * self.ce_loss_fn(preds, gt_classes)
    

class CompoundTemperatureCELoss(nn.Module):
    def __init__(self, T: float, kd_ce_w: float, gt_ce_w: float) -> None:
        super().__init__()

        self.T = T
        self.kd_ce_w = kd_ce_w
        self.gt_ce_w = gt_ce_w

        self.ce_loss_fn = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, student_logits, teacher_logits, gt_classes):
        soft_targets = nn.functional.softmax(teacher_logits / self.T, dim=-1)
        soft_prob = nn.functional.log_softmax(student_logits / self.T, dim=-1)

        soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size()[0] * (self.T**2)

        gt_loss = self.ce_loss_fn(student_logits, gt_classes)

        loss = self.kd_ce_w * soft_targets_loss + self.gt_ce_w * gt_loss
        return loss
    

class AMapTempLoss(nn.Module):
    def __init__(self, config: Dict) -> None:
        super().__init__()

        self.temp_loss = CompoundTemperatureCELoss(
            T=config.T,
            kd_ce_w=config.kd_ce_w,
            gt_ce_w=config.gt_ce_w,
        )

        self.L1_fn = nn.L1Loss(reduction='mean')

        self.temp_w = config.temp_loss_w
        self.am_w = config.am_loss_w

    def forward(self, student_logits, teacher_logits, gt_classes, target_ams, student_ams):
        temp_part = self.temp_loss(student_logits, teacher_logits, gt_classes)

        am_diffs = []
        for target_am, student_am in zip (target_ams, student_ams):
            am_diffs.append(self.L1_fn(target_am, student_am))
        am_part = sum(am_diffs) / len(am_diffs)
        return self.temp_w * temp_part + self.am_w * am_part


class BlockwithRes(nn.Module):

    def __init__(self, conv, bn, add_relu: bool = True, downsample: Callable = None) -> None:
        super().__init__()

        self.conv = conv
        self.bn = bn
        self.relu = nn.ReLU() if add_relu else nn.Identity()
        self.downsample = downsample

    def forward(self, x):
        # print('Initial x: ', x.shape)
        identity = x
        out = self.bn(self.conv(x))
        # print('X after conv: ', out.shape)
        if self.downsample is not None:
            identity = self.downsample(x)
            # print('Id after downsample: ', identity.shape)
            out = F.adaptive_avg_pool2d(out, identity.shape[2:])
            # print('Out after avg pool: ', out.shape)
        out += identity
        return self.relu(out)
    
    

class DepthSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int, stride: int = 1):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = (stride, stride)
        self.padding = padding

        self.depthwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=True,
            groups=in_channels
        )
        self.pointwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            padding=0,
            stride=1
        )

    def forward(self, x):
        x = self.depthwise(x)
        return self.pointwise(x)
    

class BlockWithAMap(nn.Module):
    """Saves activation map after each forward pass"""

    def __init__(self, block):
        super().__init__()
        self.block = block
    
    def forward(self, x):
        am = self.block(x)
        self.activation_map = am
        return am


class BlockWithSkip(nn.Module):

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return x + self.block(x)