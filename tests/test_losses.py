"""The objective of Eq. 4, and the metrics that report on it.

Each test here corresponds to a way the shipped code could compute a plausible
number for the wrong quantity: a loss weight that does not mean what the paper
says it means, a distance that is not the one Eq. 3 defines, a 'CE' criterion
that is not a cross-entropy against anything, a metric comparing logits to
probabilities.
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from deep_to_shallow.evaluate import METRICS, get_metric
from deep_to_shallow.factories import build_criterion, build_optimizer, decay_parameter_groups
from deep_to_shallow.losses import (
    AMapTempLoss, CompoundTemperatureCELoss, get_amap_distance,
)


def _loss_config(**overrides):
    config = dict(T=10, w_D=1.97, w_CE=0.225, w_A=0.14, criterion_name='AMapTempLoss')
    config.update(overrides)
    return SimpleNamespace(**config)


# --- Eq. 4 ------------------------------------------------------------------

def test_the_combined_loss_is_the_weighted_sum_of_eq_4():
    """L_Comb = w_CE * L_CE + w_D * L_D + w_A * L_A, with no fourth weight.

    There used to be a `temp_loss_w` in front of the first two terms. It was
    always 1.0, and Eq. 4 has no weight in that position - so a config setting
    it to anything else was silently running a different objective.
    """
    torch.manual_seed(0)
    config = _loss_config()
    loss_fn = AMapTempLoss(config)

    student = torch.randn(4, 10)
    teacher = torch.randn(4, 10)
    gt = torch.randint(0, 10, (4,))
    reference_am, shrunk_am = torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8)

    combined = loss_fn(student, teacher, gt, [reference_am], [shrunk_am])

    distillation_and_ce = CompoundTemperatureCELoss(
        T=config.T, w_D=config.w_D, w_CE=config.w_CE)(student, teacher, gt)
    alignment = nn.L1Loss()(reference_am, shrunk_am)

    assert combined == pytest.approx(
        float(distillation_and_ce + config.w_A * alignment), rel=1e-5)


def test_the_weights_are_read_under_the_papers_names():
    """w_D scales the distillation term and w_CE the ground-truth one, not the reverse."""
    torch.manual_seed(0)
    student, teacher = torch.randn(4, 10), torch.randn(4, 10)
    gt = torch.randint(0, 10, (4,))

    distillation_only = CompoundTemperatureCELoss(T=10, w_D=1.0, w_CE=0.0)(student, teacher, gt)
    ground_truth_only = CompoundTemperatureCELoss(T=10, w_D=0.0, w_CE=1.0)(student, teacher, gt)

    assert ground_truth_only == pytest.approx(float(F.cross_entropy(student, gt)), rel=1e-5)
    assert distillation_only != pytest.approx(float(ground_truth_only))


# --- Eq. 3 ------------------------------------------------------------------

def test_the_activation_distance_is_configurable_and_l1_is_the_default():
    reference_am = torch.zeros(2, 3, 4, 4)
    shrunk_am = torch.full((2, 3, 4, 4), 2.0)

    # L1: the elementwise mean -> 2. L2: the squared norm per sample, averaged
    # over the batch -> 3 * 4 * 4 * 4 = 192. Not interchangeable, which is the
    # whole reason the key exists.
    assert float(get_amap_distance('L1')(reference_am, shrunk_am)) == pytest.approx(2.0)
    assert float(get_amap_distance('L2')(reference_am, shrunk_am)) == pytest.approx(192.0)
    assert get_amap_distance() is get_amap_distance('L1')


def test_an_unknown_activation_distance_is_refused():
    with pytest.raises(NotImplementedError, match='amap_distance'):
        get_amap_distance('cosine')


def test_the_configured_distance_is_the_one_the_loss_uses():
    torch.manual_seed(0)
    student, teacher = torch.randn(4, 10), torch.randn(4, 10)
    gt = torch.randint(0, 10, (4,))
    maps = [torch.randn(4, 3, 8, 8)], [torch.randn(4, 3, 8, 8)]

    with_l1 = AMapTempLoss(_loss_config(amap_distance='L1'))(student, teacher, gt, *maps)
    with_l2 = AMapTempLoss(_loss_config(amap_distance='L2'))(student, teacher, gt, *maps)

    assert float(with_l1) != pytest.approx(float(with_l2))


# --- criterion routing ------------------------------------------------------

def test_the_CE_criterion_is_a_cross_entropy_against_the_labels():
    """Figure 3's "Full train (CE)" curve.

    'CE' used to be handed the Reference's raw logits as a float target, which
    nn.CrossEntropyLoss reads as a class distribution - computing
    -sum(logit * log_softmax(pred)), a quantity that is not a cross-entropy
    against the labels or against the teacher.
    """
    torch.manual_seed(0)
    preds, reference_logits = torch.randn(4, 10), torch.randn(4, 10)
    gt = torch.randint(0, 10, (4,))

    criterion = build_criterion(SimpleNamespace(criterion_name='CE'))
    value = criterion(preds, reference_logits, F.softmax(reference_logits, dim=1), gt, [], [])

    assert float(value) == pytest.approx(float(F.cross_entropy(preds, gt)), rel=1e-6)


def test_the_L1_criterion_still_compares_logits_to_logits():
    torch.manual_seed(0)
    preds, reference_logits = torch.randn(4, 10), torch.randn(4, 10)

    criterion = build_criterion(SimpleNamespace(criterion_name='L1'))
    value = criterion(preds, reference_logits, F.softmax(reference_logits, dim=1),
                      torch.zeros(4, dtype=torch.long), [], [])

    assert float(value) == pytest.approx(float(nn.L1Loss()(preds, reference_logits)), rel=1e-6)


# --- metrics ----------------------------------------------------------------

def test_every_reference_metric_names_the_representation_it_wants():
    """'reference' used to mean probabilities for every metric, including L1."""
    assert METRICS['avg_L1'][1] == 'reference_logits'
    assert METRICS['avg_correspondence_Acc'][1] == 'reference_logits'
    # soft-target cross-entropy is defined against a distribution
    assert METRICS['avg_CE'][1] == 'reference_probs'


def test_avg_L1_is_zero_when_the_two_models_agree():
    """It compares like with like, so identical outputs are distance zero.

    Against a probability tensor this was ~0.1 for a *perfect* Shrunk model, and
    it was logged every epoch of every run.
    """
    metric_fn, target = get_metric('avg_L1')
    logits = torch.randn(4, 10)

    assert target == 'reference_logits'
    assert float(metric_fn(logits, logits)) == pytest.approx(0.0)


def test_both_readings_of_eq_3_are_available_as_metrics():
    for name in ('avg_L1_AMap_difference', 'avg_L2_AMap_difference'):
        assert get_metric(name)[1] == 'amap'


# --- weight decay -----------------------------------------------------------

def test_weight_decay_does_not_reach_biases():
    """A bias is a per-channel constant; shrinking it is not simplifying anything.

    With one small layer per block being fitted, a penalty on the wrong tensors
    is a large fraction of the gradient rather than a rounding error.
    """
    conv = nn.Conv2d(4, 8, 3)
    optimizer = build_optimizer(
        SimpleNamespace(optimizer_name='SGD', lr=0.1, weight_decay=6e-4, momentum=0.9),
        list(conv.parameters()))

    decays = {group['weight_decay']: [p.shape for p in group['params']]
              for group in optimizer.param_groups}

    assert decays[6e-4] == [conv.weight.shape]
    assert decays[0.0] == [conv.bias.shape]


def test_a_zero_weight_decay_still_builds_one_group():
    """Nothing to split, so nothing is split - the optimizer looks as it did."""
    conv = nn.Conv2d(4, 8, 3)
    groups = decay_parameter_groups(list(conv.parameters()), 0.0)

    assert len(groups) == 1
    assert len(groups[0]['params']) == 2


def test_both_groups_are_visible_to_the_learning_rate_schedules():
    """LinearWarmup and the decays write param_groups[i]['lr'], so both need one."""
    conv = nn.Conv2d(4, 8, 3)
    optimizer = build_optimizer(
        SimpleNamespace(optimizer_name='SGD', lr=0.1, weight_decay=6e-4, momentum=0.9),
        list(conv.parameters()))

    assert all('lr' in group for group in optimizer.param_groups)
    assert len(optimizer.param_groups) == 2
