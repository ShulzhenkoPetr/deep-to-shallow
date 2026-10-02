"""The learning-rate schedule must warm up, then decay, and never do both.

The regression these guard against: the warmup used to be a ``LambdaLR``, which
writes an absolute ``base_lr * factor`` every batch. Running it alongside
``StepLR``, which applies a multiplicative ``lr * gamma`` once per epoch, meant
every decay was undone by the next batch - the rate oscillated between ``lr``
and ``lr * gamma`` and ``sch_step``/``sch_gamma`` had no effect on training.

Nothing in the rest of the suite can see that: the training tests run one or two
epochs at a fixed rate and never look at ``param_groups[0]['lr']``.
"""
from types import SimpleNamespace

import pytest
import torch

from deep_to_shallow.factories import LinearWarmup, build_schedulers

BASE_LR = 1.0
STEPS_PER_EPOCH = 4


def _schedule(epochs: int = 6, warmup: int = 3, **scheduler_kwargs):
    """The learning rate each batch of a run would actually use."""
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=BASE_LR)
    config = SimpleNamespace(nbr_warmup_batches=warmup, num_epochs=epochs,
                             **scheduler_kwargs)
    schedulers = build_schedulers(config, optimizer, steps_per_epoch=STEPS_PER_EPOCH)

    seen = []
    for _ in range(epochs):
        for _ in range(STEPS_PER_EPOCH):
            seen.append(schedulers.lr)
            optimizer.step()
            schedulers.step_batch()
        schedulers.step_epoch()
    return seen


def test_warmup_rises_linearly_to_the_base_rate():
    seen = _schedule(warmup=3, scheduler_name=None)

    assert seen[:3] == pytest.approx([BASE_LR / 3, 2 * BASE_LR / 3, BASE_LR])
    assert seen[3:] == pytest.approx([BASE_LR] * (len(seen) - 3))


def test_step_decay_survives_the_warmup():
    """The regression: every decay used to be overwritten by the next batch."""
    seen = _schedule(epochs=6, warmup=3, scheduler_name='StepLR',
                     sch_step=2, sch_gamma=0.1)
    after_warmup = seen[3:]

    assert all(later <= earlier for earlier, later in zip(after_warmup, after_warmup[1:])), \
        f'the learning rate is not monotonically non-increasing after warmup: {after_warmup}'

    # two decays over six epochs at sch_step=2
    assert seen[-1] == pytest.approx(BASE_LR * 0.1 ** 2)


def test_decay_happens_once_per_sch_step_epochs():
    seen = _schedule(epochs=6, warmup=0, scheduler_name='StepLR',
                     sch_step=2, sch_gamma=0.5)
    per_epoch = [seen[e * STEPS_PER_EPOCH] for e in range(6)]

    assert per_epoch == pytest.approx([1.0, 1.0, 0.5, 0.5, 0.25, 0.25])


def test_the_rate_is_constant_within_an_epoch_under_step_decay():
    """StepLR is an epoch-level schedule; nothing should move it mid-epoch."""
    seen = _schedule(epochs=4, warmup=0, scheduler_name='StepLR',
                     sch_step=1, sch_gamma=0.5)

    for epoch in range(4):
        batch_lrs = seen[epoch * STEPS_PER_EPOCH:(epoch + 1) * STEPS_PER_EPOCH]
        assert batch_lrs == pytest.approx([batch_lrs[0]] * STEPS_PER_EPOCH)


def test_one_cycle_takes_over_after_the_warmup():
    """Only one of the two writes the rate at a time.

    Previously both did, every batch, and the cycle simply won - the warmup was
    a no-op. Now the warmup owns its window and the cycle owns the rest.
    """
    warmup_batches = 3
    seen = _schedule(epochs=6, warmup=warmup_batches, scheduler_name='OneCycleLR',
                     max_lr=0.1)

    warmed, cycled = seen[:warmup_batches], seen[warmup_batches:]

    # the warmup ramps its own window
    assert warmed[0] < warmed[1] < warmed[2]
    # then the cycle runs: up to max_lr and back down again
    peak = cycled.index(max(cycled))
    assert max(cycled) == pytest.approx(0.1, rel=0.05)
    assert 0 < peak < len(cycled) - 1
    assert cycled[-1] < max(cycled)


def test_warmup_hands_over_at_exactly_the_base_rate():
    """A multiplicative decay compounds from here, so the handover must be exact."""
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=BASE_LR)
    warmup = LinearWarmup(optimizer, nbr_warmup_batches=5)

    for _ in range(5):
        assert warmup.active
        warmup.step()

    assert not warmup.active
    assert optimizer.param_groups[0]['lr'] == pytest.approx(BASE_LR)


def test_a_finished_warmup_never_touches_the_rate_again():
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=BASE_LR)
    warmup = LinearWarmup(optimizer, nbr_warmup_batches=2)
    for _ in range(2):
        warmup.step()

    optimizer.param_groups[0]['lr'] = 0.017      # as a decay scheduler would
    for _ in range(10):
        warmup.step()

    assert optimizer.param_groups[0]['lr'] == pytest.approx(0.017)


def test_zero_warmup_batches_is_a_no_op():
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=BASE_LR)
    warmup = LinearWarmup(optimizer, nbr_warmup_batches=0)

    assert not warmup.active
    warmup.step()
    assert optimizer.param_groups[0]['lr'] == pytest.approx(BASE_LR)
