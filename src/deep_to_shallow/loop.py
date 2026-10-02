"""The fine-tuning loop for the paper's layer-merging method (Algorithm 1).

deep_to_shallow.shrink builds the frozen Reference model and the trainable
Shrunk model (lines 1-2). train_shrunk_model runs the for-each-minibatch part
(lines 3-8), optimising only the merged layers under the combined loss (Eq. 4).

This module has no CLI/hydra concerns - see the root-level kd_train.py and
optuna_optimize.py scripts for how it's invoked.
"""
from typing import Callable, Dict, List

from tqdm import tqdm
import torch
from torch import nn
from torch.nn.functional import softmax
from torch.utils.data import DataLoader
from torch.profiler import profile, ProfilerActivity

from deep_to_shallow.analytical import analytical_distances
from deep_to_shallow.datasets import get_dataloaders
from deep_to_shallow.evaluate import validate_shrunk
from deep_to_shallow.factories import (
    Criterion, Schedulers, build_criterion, build_optimizer, build_schedulers,
)
from deep_to_shallow.shrink import ShrunkSetup
from deep_to_shallow.utils import AverageMeter, ModelCheckpoint, batch_to_device, set_seed


def checkpoint_dir(config: Dict) -> str:
    """Where this run's checkpoints go: <saving_path>/<dataset_name>/<exp_name>/."""
    saving_path = config.saving_path.rstrip('/')
    return f'{saving_path}/{config.dataset_name}/{config.exp_name}/'


def log_analytical_distance(setup: ShrunkSetup, config: Dict, logger) -> None:
    """Logs how far each learned merged layer is from the closed-form solution.

    Only meaningful for the zero-padding configurations where an analytical
    solution exists (Table 1); a no-op otherwise. The distances themselves are
    computed in analytical.py, which is where the solution comes from.

    Blocks with no comparable solution are reported as a count, and their
    reasons printed once, rather than as strings sharing a namespace with the
    numbers.
    """
    if logger is None or not setup.has_analytical:
        return

    distances, skipped = analytical_distances(
        setup.merged_blocks, distance=getattr(config, 'amap_distance', 'L1'))

    if skipped and not getattr(log_analytical_distance, '_reported', False):
        log_analytical_distance._reported = True
        print('No analytical comparison for: '
              + '; '.join(f'{label} ({reason})' for label, reason in skipped))

    if distances or skipped:
        logger.log({**distances, 'analytical-skipped': len(skipped)})


def train_shrunk_model(setup: ShrunkSetup, config: Dict, device, logger) -> nn.Module:
    """Fine-tunes the Shrunk model's merged layers against the frozen Reference
    model (Algorithm 1 lines 3-8), using the combined loss (Eq. 4)."""

    set_seed(config.seed, deterministic=getattr(config, 'deterministic', False))

    if config.num_epochs < 1:
        raise ValueError(
            f"num_epochs is {config.num_epochs}; there is nothing to train. Use "
            "evaluate.compare_reference_and_shrunk to score an untrained Shrunk model.")

    loaders = get_dataloaders(config, size_train_set=0.9, transform_train=True)
    train_dataloader = loaders.train
    val_dataloader = loaders.val
    test_dataloader = loaders.test

    criterion = build_criterion(config)
    # only the merged layers are optimized (Algorithm 1); build_shrunk_model has
    # already asserted that, so this just reads the list
    trainable_params = setup.trainable_parameters()
    optimizer = build_optimizer(config, trainable_params)
    schedulers = build_schedulers(config, optimizer, steps_per_epoch=len(train_dataloader))

    model_checkpoint = ModelCheckpoint(
        monitor=config.monitor_metric,
        output_path=checkpoint_dir(config),
        top_k=config.k_ckpts,
        mode=config.ckpt_mode,
        config=config,
    )
    model_checkpoint.save_config()

    cumulative_flops = 0
    tested_this_epoch = False

    for epoch in tqdm(range(config.num_epochs), desc=f'Train {config.num_epochs} epochs'):
        epoch_flops = train_epoch(setup, train_dataloader,
                    criterion, optimizer, schedulers, trainable_params,
                    logger, config, epoch, device, track_flops=config.track_flops)

        cumulative_flops += epoch_flops
        if config.track_flops and logger is not None:
            logger.log({"Total_FLOPs": cumulative_flops, "Epoch": epoch})

        schedulers.step_epoch()
        if val_dataloader is not None:
            val_metrics_dict = validate_shrunk(setup, val_dataloader, config, 'val', logger, epoch, device)
            model_checkpoint.update(val_metrics_dict, setup.shrunk, epoch)

        tested_this_epoch = (test_dataloader is not None and config.test_each_nbr_epochs > 0
                             and epoch % config.test_each_nbr_epochs == 0)
        if tested_this_epoch:
            validate_shrunk(setup, test_dataloader, config, 'test', logger, epoch, device)

        log_analytical_distance(setup, config, logger)

    model_checkpoint.save_final(setup.shrunk, epoch)
    print(f'Saved Shrunk model checkpoints:\n{model_checkpoint.summary()}')

    # final test pass - skipped when the last epoch's schedule already ran it,
    # which would otherwise evaluate and log the same weights twice
    if test_dataloader is not None and not tested_this_epoch:
        validate_shrunk(setup, test_dataloader, config, 'test', logger, epoch, device)

    return setup.shrunk


def _train_step(setup: ShrunkSetup, imgs, gt_classes, criterion: Criterion,
                optimizer: Callable):
    """One forward/backward pass over both models (Algorithm 1 lines 4-7)."""
    with torch.no_grad():
        reference_logits = setup.reference(imgs)
        targets = softmax(reference_logits, dim=1)

    preds = setup.shrunk(imgs)

    optimizer.zero_grad()
    loss = criterion(preds, reference_logits, targets, gt_classes,
                     setup.reference_amaps(), setup.shrunk_amaps())
    loss.backward()

    return loss


def train_epoch(
        setup: ShrunkSetup,
        train_dataloader: DataLoader,
        criterion: Criterion,
        optimizer: Callable,
        schedulers: Schedulers,
        trainable_params: List[torch.nn.Parameter],
        logger,
        config: Dict,
        epoch: int,
        device,
        track_flops=False) -> int:
    """One pass over the training data; returns the epoch's estimated FLOPs."""

    setup.reference.eval()
    setup.shrunk.eval()

    # the combined objective of Eq. 4, whichever criterion_name selects - not a
    # mean absolute error, which is what this key used to say it was
    loss_meter = AverageMeter(name='train/avg_loss', logger=logger)
    epoch_flops = 0

    for batch_idx, batch in enumerate(train_dataloader):
        imgs, gt_classes = batch_to_device(batch, config, device)

        if track_flops and batch_idx == 0:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
                with_flops=True) as prof:
                loss = _train_step(setup, imgs, gt_classes, criterion, optimizer)

            flops_per_step = sum([evt.flops for evt in prof.key_averages()])
            epoch_flops = flops_per_step * len(train_dataloader)
        else:
            loss = _train_step(setup, imgs, gt_classes, criterion, optimizer)

        if schedulers.clips_gradients:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)

        optimizer.step()
        schedulers.step_batch()

        loss_meter.update(loss.detach(), imgs.shape[0])

    if logger is not None:
        loss_meter.log_average(epoch)

    return epoch_flops
