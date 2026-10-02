"""Construction of the training objective, optimizer and learning-rate schedules.

The loss functions take different arguments from one another - the combined
objective of Eq. 4 needs activation maps, plain distillation needs only logits.
build_criterion wraps whichever is configured in a uniform callable, so the
training loop can call it one way and never branch on criterion_name.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch
from torch import nn
from torch.optim.lr_scheduler import OneCycleLR, StepLR

from deep_to_shallow.losses import (
    AMapTempLoss, CompoundCELoss, CompoundTemperatureCELoss,
)

DEFAULT_WARMUP_BATCHES = 300


# --------------------------------------------------------------------------- #
# criterion
# --------------------------------------------------------------------------- #

def _build_amap_temp(config):
    return AMapTempLoss(config=config)


def _build_compound_temperature_ce(config):
    return CompoundTemperatureCELoss(T=config.T, w_D=config.w_D, w_CE=config.w_CE)


def _build_compound_ce(config):
    return CompoundCELoss(w_D=config.w_D, w_CE=config.w_CE)


LOSS_BUILDERS = {
    'AMapTempLoss': _build_amap_temp,
    'CompoundTemperatureCE': _build_compound_temperature_ce,
    'CompoundCE': _build_compound_ce,
    # plain cross-entropy against the ground-truth labels - the "Full train
    # (CE)" baseline of Figure 3, and the only entry here that does not look at
    # the Reference at all
    'CE': lambda config: nn.CrossEntropyLoss(reduction='mean'),
    # plain L1 between Shrunk and Reference logits; used to be the silent
    # fallback for any unrecognised name, so it needs a name of its own
    'L1': lambda config: nn.L1Loss(reduction='mean'),
}

# how each loss is invoked, given everything a step produces
LOSS_CALLS = {
    'AMapTempLoss':
        lambda fn, preds, logits, probs, gt, ref_ams, shr_ams: fn(preds, logits, gt, ref_ams, shr_ams),
    'CompoundTemperatureCE':
        lambda fn, preds, logits, probs, gt, ref_ams, shr_ams: fn(preds, logits, gt),
    'CompoundCE':
        lambda fn, preds, logits, probs, gt, ref_ams, shr_ams: fn(preds, probs, gt),
    # Eq. 1: against the labels, not the teacher. This used to go through
    # _default_call, which handed nn.CrossEntropyLoss the Reference's *raw
    # logits* as a float target - read as a class distribution, that computes
    # -sum(logit * log_softmax(pred)), which is not a cross-entropy against
    # anything, and it is what the 'Full train (CE)' curve of Figure 3 would
    # have been plotting
    'CE':
        lambda fn, preds, logits, probs, gt, ref_ams, shr_ams: fn(preds, gt),
}


def _default_call(fn, preds, logits, probs, gt, ref_ams, shr_ams):
    """The L1 fallback compares Shrunk to Reference logits."""
    return fn(preds, logits)


class Criterion:
    """A loss function with a call signature that doesn't depend on which it is.

    Call it as
    ``criterion(preds, reference_logits, reference_probs, gt_classes,
    reference_amaps, shrunk_amaps)``; arguments the underlying loss doesn't use
    are dropped.
    """

    def __init__(self, loss_fn: Callable, call: Callable, name: str) -> None:
        self.loss_fn = loss_fn
        self.name = name
        self._call = call

    def __call__(self, preds, reference_logits, reference_probs, gt_classes,
                 reference_amaps, shrunk_amaps):
        return self._call(self.loss_fn, preds, reference_logits, reference_probs,
                          gt_classes, reference_amaps, shrunk_amaps)

    def __repr__(self) -> str:
        return f'Criterion({self.name}: {type(self.loss_fn).__name__})'


def build_criterion(config: Dict, loss_fn: Optional[Callable] = None) -> Criterion:
    """The configured loss (Eq. 4 and its variants), wrapped for uniform calling.

    Pass loss_fn to supply an already-built loss - the hyperparameter search
    constructs its own from trial-suggested weights.
    """
    name = config.criterion_name

    if loss_fn is None:
        # an unrecognised name used to fall back to L1 silently, so a typo in
        # criterion_name trained a different objective and reported it under
        # the name that was asked for
        if name not in LOSS_BUILDERS:
            raise NotImplementedError(
                f"unknown criterion_name {name!r}; expected one of {sorted(LOSS_BUILDERS)}")
        loss_fn = LOSS_BUILDERS[name](config)

    return Criterion(loss_fn, LOSS_CALLS.get(name, _default_call), name)


# --------------------------------------------------------------------------- #
# optimizer
# --------------------------------------------------------------------------- #

def decay_parameter_groups(params, weight_decay: float) -> List[Dict]:
    """Splits the trainable tensors into decayed and undecayed groups.

    Weight decay is an L2 penalty on the *kernel*: it expresses a preference for
    a smaller-norm linear map. A bias is a per-output-channel constant, and
    shrinking it towards zero shifts the function the merged layer computes
    without making it any simpler - and this method fits exactly one small layer
    per block, so a penalty applied to the wrong tensors is a large fraction of
    the total gradient rather than a rounding error.

    The split is on rank: everything with one dimension or fewer (biases, and
    any BatchNorm scale/shift that is ever unfrozen) is exempt. Rank rather than
    name, because the optimizer is handed a list of tensors, not a module.

    A single group is returned when the split would be empty either way, so an
    optimizer built with ``weight_decay: 0`` still looks exactly as it did.
    """
    if weight_decay == 0:
        return [{'params': list(params), 'weight_decay': 0.0}]

    decayed = [p for p in params if p.ndim > 1]
    undecayed = [p for p in params if p.ndim <= 1]

    groups = []
    if decayed:
        groups.append({'params': decayed, 'weight_decay': weight_decay})
    if undecayed:
        groups.append({'params': undecayed, 'weight_decay': 0.0})
    return groups


def build_optimizer(config: Dict, params) -> torch.optim.Optimizer:
    """Adam or SGD, per config.optimizer_name.

    Note that ``LinearWarmup`` and the decay schedules read
    ``optimizer.param_groups``, so both groups below are warmed up and decayed
    together - the split governs weight decay only.
    """
    # each group carries its own weight_decay, so none is passed here: a default
    # alongside per-group values reads as if it applied to both
    groups = decay_parameter_groups(params, float(config.weight_decay))

    if config.optimizer_name == 'Adam':
        return torch.optim.Adam(
            params=groups,
            lr=float(config.lr),
            betas=(0.9, 0.999),
            eps=1e-5,
        )

    return torch.optim.SGD(
        params=groups,
        lr=float(config.lr),
        momentum=config.momentum,
    )


# --------------------------------------------------------------------------- #
# schedulers
# --------------------------------------------------------------------------- #

class LinearWarmup:
    """Linear learning-rate warmup over the first N optimizer steps.

    Deliberately *not* an ``LRScheduler``. Two schedulers on one optimizer both
    write ``param_group['lr']``, and they disagree about what that write means:
    ``LambdaLR`` sets an absolute ``base_lr * factor`` while ``StepLR`` applies
    a multiplicative ``lr * gamma``. Running a LambdaLR warmup once per batch
    alongside a StepLR decay once per epoch therefore undid every decay on the
    very next batch - the learning rate oscillated between ``lr`` and
    ``lr * gamma`` instead of decaying, and ``sch_step``/``sch_gamma`` had no
    effect on training.

    This class owns the learning rate *only while it is warming up*. When the
    window closes it leaves the rate at exactly ``base_lr`` and never touches it
    again, so the configured schedule takes over from a clean starting point and
    is the sole writer from then on.
    """

    def __init__(self, optimizer, nbr_warmup_batches: int = DEFAULT_WARMUP_BATCHES) -> None:
        self.optimizer = optimizer
        self.nbr_warmup_batches = max(0, int(nbr_warmup_batches))
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.batch = 0

        if self.active:
            self._set(self._factor())

    @property
    def active(self) -> bool:
        """True while the warmup still owns the learning rate."""
        return self.batch < self.nbr_warmup_batches

    def _factor(self) -> float:
        return (self.batch + 1) / self.nbr_warmup_batches

    def _set(self, factor: float) -> None:
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group['lr'] = base_lr * factor

    def step(self) -> None:
        if not self.active:
            return
        self.batch += 1
        # hand over at exactly base_lr, so a multiplicative decay starts from it
        self._set(self._factor() if self.active else 1.0)

    def get_last_lr(self) -> List[float]:
        return [group['lr'] for group in self.optimizer.param_groups]


def build_warmup(config: Dict, optimizer) -> LinearWarmup:
    """Linear warmup over the first config.nbr_warmup_batches batches."""
    return LinearWarmup(optimizer, nbr_warmup_batches=config.nbr_warmup_batches)


@dataclass
class Schedulers:
    """The schedules in use, and when each of them advances.

    Exactly one of them writes the learning rate at any moment: the warmup while
    it is active, then ``cycle`` (per batch) or ``step_lr`` (per epoch). Keeping
    that here means the training loop doesn't have to inspect scheduler_name.
    """

    warmup: LinearWarmup
    step_lr: Optional[StepLR] = None
    cycle: Optional[OneCycleLR] = None

    @property
    def clips_gradients(self) -> bool:
        """OneCycleLR runs at high learning rates, so gradients are clipped."""
        return self.cycle is not None

    @property
    def lr(self) -> float:
        """The rate the next optimizer step will use."""
        return self.warmup.optimizer.param_groups[0]['lr']

    def step_batch(self) -> None:
        if self.warmup.active:
            self.warmup.step()
            return
        if self.cycle is not None:
            self.cycle.step()

    def step_epoch(self) -> None:
        if self.warmup.active:
            return                  # the warmup still owns the learning rate
        if self.step_lr is not None:
            self.step_lr.step()


def build_schedulers(config: Dict, optimizer, steps_per_epoch: int) -> Schedulers:
    """Warmup plus whichever schedule config.scheduler_name selects.

    The decay is constructed first so that the warmup reads the rate the decay
    starts from - OneCycleLR, for one, rewrites the optimizer's lr in __init__.
    """
    scheduler_name = getattr(config, 'scheduler_name', None)

    step_lr = None
    cycle = None
    if scheduler_name == 'StepLR':
        step_lr = StepLR(optimizer, step_size=config.sch_step, gamma=config.sch_gamma)
    elif scheduler_name == 'OneCycleLR':
        cycle = OneCycleLR(optimizer=optimizer,
                           max_lr=config.max_lr,
                           steps_per_epoch=steps_per_epoch,
                           epochs=config.num_epochs)

    return Schedulers(warmup=build_warmup(config, optimizer), step_lr=step_lr, cycle=cycle)
