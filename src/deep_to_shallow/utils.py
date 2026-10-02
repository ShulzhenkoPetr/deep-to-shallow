"""Shared helpers: metric meters, seeding, model freezing, accuracy functions
and checkpointing.

The replacement-layer modules live in modules.py and the loss functions in
losses.py.
"""
from typing import Dict, List
from types import SimpleNamespace
import os
import random
import yaml
import numpy as np
import torch
from torch import nn
from torch.nn.functional import softmax

from omegaconf import OmegaConf, DictConfig, ListConfig

def load_config(config_path: str) -> DictConfig:
    """Reads a YAML config via OmegaConf (supports ${repo_root:} interpolation, see paths.py)."""
    return OmegaConf.load(config_path)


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
        # detached unconditionally: the running sum lives for a whole epoch, and
        # a graph-attached value would keep every batch's autograd nodes alive
        # with it (and hand a grad-requiring tensor to wandb)
        if isinstance(val, torch.Tensor):
            val = val.detach()
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def log_average(self, epoch: int = None):
        """Logs the running average, if there is anywhere to log it to.

        Guarded here rather than at each call site: a null logger is the normal
        case for the hyperparameter search and for tests, and one caller
        (compare_reference_and_shrunk) had no guard and crashed on it.
        """
        if self.logger is None:
            return
        self.logger.log({self.name: self.avg})


def set_seed(seed: int = 42, deterministic: bool = False):
    """Seeds the RNGs, and picks a cuDNN policy.

    Seeding fixes the data order, the split and the initialisation of the
    merged layers, which is what makes two runs of the same config comparable.

    It does *not* make a GPU run bit-reproducible: cuDNN picks non-deterministic
    algorithms unless told otherwise. ``deterministic=True`` asks for
    reproducible kernels and disables autotuning, at a real throughput cost;
    the default leaves autotuning on, which is the right trade for the fixed
    input shapes this repo trains on.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def freeze_model(model: nn.Module) -> None:
    '''Freezes all layers in the model'''
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_model(model: nn.Module) -> None:
    """Makes every parameter trainable again (the ``freeze: none`` baselines).

    Note that this changes what the optimizer sees, not what BatchNorm does:
    the training loop keeps both models in ``eval()``, so running statistics
    stay fixed either way (subsection 3.3).
    """
    for param in model.parameters():
        param.requires_grad = True


def batch_to_device(batch, config, device):
    """Unpacks an (images, labels) batch onto the device.

    Every dataset in ``deep_to_shallow.datasets`` is labelled, so this is the
    single unpacking convention - both the training loop and the evaluators go
    through here rather than each assuming their own shape.
    """
    if len(batch) != 2:
        raise ValueError(
            f"expected an (images, labels) batch, got {len(batch)} element(s); every "
            "dataset in deep_to_shallow.datasets yields labels")
    imgs, gt_classes = batch
    imgs = imgs.to(device, non_blocking=config.pin_memory)
    gt_classes = gt_classes.to(device, non_blocking=config.pin_memory)
    return imgs, gt_classes


def acc_fn(preds, targets):
    return torch.sum(preds == targets) / preds.shape[0]

def acc_fn_from_logits(preds, targets):
    if targets.ndim == 2 and targets.shape[-1] > 1:
        targets = targets.argmax(dim=1)
    preds = softmax(preds, dim=1).argmax(dim=1)

    return acc_fn(preds, targets)


class ModelCheckpoint:
    """Saves the top-k Shrunk models by a monitored metric, plus the final epoch.

    Checkpoints are written as they are found rather than held in memory until
    the end, so a run that dies at epoch 180 still leaves usable weights behind.
    Each file is a plain state_dict for the whole Shrunk model, so it can be
    loaded with ``model.load_state_dict(torch.load(path))``; the config that
    produced it is saved alongside as config.yaml.
    """

    def __init__(self,
                 monitor: str,
                 output_path: str,
                 top_k: int = 1,
                 mode: str = 'max',
                 config: SimpleNamespace = None,
                 save_last: bool = True) -> None:
        if mode not in ('max', 'min'):
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")

        self.monitor = monitor
        self.top_k = top_k
        self.mode = mode
        self.save_last = save_last

        if not output_path.endswith('/'):
            output_path += '/'
        os.makedirs(output_path, exist_ok=True)
        self.output_path = output_path

        self.config = config
        # (value, epoch, path) per kept epoch - a list, not a dict keyed by
        # value, because two epochs can score identically
        self.saved = []
        self.last_path = None

    def _worst_index(self) -> int:
        values = [value for value, _, _ in self.saved]
        return (values.index(min(values)) if self.mode == 'max'
                else values.index(max(values)))

    def _is_better(self, value: float) -> bool:
        if len(self.saved) < self.top_k:
            return True
        worst = self.saved[self._worst_index()][0]
        return value > worst if self.mode == 'max' else value < worst

    def _evict_worst(self) -> None:
        _, _, path = self.saved.pop(self._worst_index())
        if os.path.exists(path):
            os.remove(path)

    def update(self, metrics_dict: Dict, model, epoch: int) -> None:
        """Records this epoch if it is among the best seen so far."""
        if self.monitor not in metrics_dict:
            raise KeyError(
                f"monitor_metric {self.monitor!r} is not among the computed metrics "
                f"{sorted(metrics_dict)}; check monitor_metric and metric_names in the config")

        value = float(metrics_dict[self.monitor])
        if not self._is_better(value):
            return

        if len(self.saved) >= self.top_k:
            self._evict_worst()

        path = f'{self.output_path}checkpoint_epoch_{epoch}.pth'
        torch.save(model.state_dict(), path)
        self.saved.append((value, epoch, path))

    def save_final(self, model, epoch: int) -> None:
        """Writes the last epoch's weights, whatever its metric.

        The paper reports end-of-training numbers, which are not necessarily a
        top-k validation epoch.
        """
        if not self.save_last:
            return
        self.last_path = f'{self.output_path}checkpoint_last_epoch_{epoch}.pth'
        torch.save(model.state_dict(), self.last_path)

    def save_config(self) -> None:
        if self.config is None:
            return
        if isinstance(self.config, (DictConfig, ListConfig)):
            OmegaConf.save(self.config, f'{self.output_path}config.yaml')
        else:
            with open(f'{self.output_path}config.yaml', 'w') as f:
                yaml.dump(vars(self.config), f, default_flow_style=False)

    def summary(self) -> str:
        best = sorted(self.saved, key=lambda entry: entry[0], reverse=self.mode == 'max')
        lines = [f'  {self.monitor}={value:.4f}  epoch {epoch}  ->  {path}'
                 for value, epoch, path in best]
        if self.last_path is not None:
            lines.append(f'  final epoch                ->  {self.last_path}')
        return '\n'.join(lines) if lines else '  (nothing saved)'


def mean_of_top_k(scores: List, k: int = 5, mode: str = 'max') -> float:
    is_reversed = mode == 'max'
    top_k_scores = sorted(scores, reverse=is_reversed)[:k]
    
    return sum(top_k_scores) / len(top_k_scores)
