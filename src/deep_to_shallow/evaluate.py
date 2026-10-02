"""Evaluation of the Shrunk model against its Reference.

validate_shrunk computes the per-epoch metrics named in config.metric_names.
compare_reference_and_shrunk reports test accuracy for both models plus how
often they agree, which is the number the paper's tables compare.
"""
from typing import Dict

import torch
from torch import nn
from torch.nn.functional import softmax
from torch.utils.data import DataLoader

from deep_to_shallow.datasets import get_test_dataloader
from deep_to_shallow.losses import get_amap_distance
from deep_to_shallow.shrink import ShrunkSetup
from deep_to_shallow.utils import (
    AverageMeter, acc_fn, acc_fn_from_logits, batch_to_device,
)


# An explicit name -> (function, what it is compared against) table.
#
# This used to dispatch on substrings in a fixed order, which made some names
# unreachable. Spelling the metrics out means an unknown name is an error
# instead of a silent mismatch.
#
# Every entry is an average over the dataset, so each must be something an
# average is meaningful for - which is why there is no per-batch maximum here.
#
# The comparison target is one of:
#   'reference_logits' - Shrunk logits against the Reference model's logits
#   'reference_probs'  - Shrunk logits against the Reference's softmax output
#   'gt'               - Shrunk output against the ground-truth labels
#   'amap'             - the paired activation maps of the two models (Eq. 3)
#
# Logits and probabilities used to be one target, always supplied as
# probabilities: 'avg_L1' was therefore an L1 distance between a *logit* tensor
# and a *probability* tensor, which is not a distance between anything, and it
# was logged every epoch of every run. Meanwhile the training loss compares
# logits to logits, so the metric and the objective disagreed about what
# "distance to the Reference" meant. Each metric now names the representation
# it wants.
#
# 'avg_CE' keeps probabilities deliberately: soft-target cross-entropy is
# defined against a distribution.
METRICS = {
    'avg_CE':                 (nn.CrossEntropyLoss(reduction='mean'), 'reference_probs'),
    'avg_L1':                 (nn.L1Loss(reduction='mean'), 'reference_logits'),
    'avg_correspondence_Acc': (acc_fn_from_logits, 'reference_logits'),
    'avg_GT_CE':              (nn.CrossEntropyLoss(reduction='mean'), 'gt'),
    'avg_GT_Acc':             (acc_fn_from_logits, 'gt'),
    # the two readings of Eq. 3, named after what they compute rather than left
    # to follow the loss's amap_distance key - a log key that changes meaning
    # with another setting is worse than two honest ones
    'avg_L1_AMap_difference': (get_amap_distance('L1'), 'amap'),
    'avg_L2_AMap_difference': (get_amap_distance('L2'), 'amap'),
}


def get_metric(metric_name):
    """Maps a metric_names entry onto (function, comparison target)."""
    try:
        return METRICS[metric_name]
    except KeyError:
        raise NotImplementedError(
            f"unknown metric {metric_name!r}; metric_names entries must be one of "
            f"{sorted(METRICS)}") from None


def validate_shrunk(
        setup: ShrunkSetup,
        val_dataloader: DataLoader,
        config: Dict,
        phase_type: str,
        logger,
        epoch: int,
        device) -> Dict:
    """Runs config.metric_names over a dataloader and returns the averages."""

    setup.reference.eval()
    setup.shrunk.eval()

    metrics = []
    for name in config.metric_names:
        metric_fn, target = get_metric(name)
        if target == 'amap' and not setup.amap_pairs:
            raise ValueError(
                f"metric {name!r} needs activation-map probes, but none were created; "
                "set is_with_AMap_loss: True or drop it from metric_names")
        metrics.append((metric_fn, target,
                        AverageMeter(name=f'{phase_type}/{name}', logger=logger)))

    with torch.no_grad():
        for batch in val_dataloader:
            imgs, gt_classes = batch_to_device(batch, config, device)

            reference_logits = setup.reference(imgs)
            reference_probs = softmax(reference_logits, dim=1)
            preds = setup.shrunk(imgs)

            targets = {'gt': gt_classes,
                       'reference_logits': reference_logits,
                       'reference_probs': reference_probs}

            for metric_fn, target, meter in metrics:
                if target == 'amap':
                    amap_diff = sum(metric_fn(reference_probe.activation_map,
                                              shrunk_probe.activation_map)
                                    for reference_probe, shrunk_probe in setup.amap_pairs)
                    meter.update(amap_diff / len(setup.amap_pairs), n=preds.shape[0])
                else:
                    meter.update(metric_fn(preds, targets[target]), n=preds.shape[0])

    if logger is not None:
        for _, _, meter in metrics:
            meter.log_average(epoch)

    return {meter.name: meter.avg for _, _, meter in metrics}


def compare_reference_and_shrunk(reference_model, shrunk_model, config: Dict, device, logger,
                                 test_dataloader: DataLoader = None) -> None:
    """Test accuracy of both models, and how often the Shrunk one agrees with the Reference.

    Pass ``test_dataloader`` to reuse one you already have. Left out, it builds
    its own - convenient, but this function is called twice per run, so on
    ImageNet that is two directory scans of the validation set for one number.
    """

    reference_model.eval()
    shrunk_model.eval()

    if test_dataloader is None:
        test_dataloader = get_test_dataloader(config)

    reference_meter = AverageMeter(name='test/avg_reference_Acc', logger=logger)
    shrunk_meter = AverageMeter(name='test/avg_shrunk_Acc', logger=logger)
    correspondence_meter = AverageMeter(name='test/avg_correspondence_Acc', logger=logger)

    with torch.no_grad():
        for batch in test_dataloader:
            imgs, targets = batch_to_device(batch, config, device)

            reference_preds = softmax(reference_model(imgs), dim=1).argmax(dim=1)
            shrunk_preds = softmax(shrunk_model(imgs), dim=1).argmax(dim=1)

            reference_meter.update(acc_fn(reference_preds, targets), n=imgs.shape[0])
            shrunk_meter.update(acc_fn(shrunk_preds, targets), n=imgs.shape[0])
            correspondence_meter.update(acc_fn(shrunk_preds, reference_preds), n=imgs.shape[0])

    reference_meter.log_average()
    shrunk_meter.log_average()
    correspondence_meter.log_average()
