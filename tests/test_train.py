"""The fine-tuning loop: it moves the merged layers and nothing else."""
import pytest
import torch

from deep_to_shallow.datasets import get_dataloaders
from deep_to_shallow.evaluate import validate_shrunk
from deep_to_shallow.factories import build_criterion, build_optimizer, build_schedulers
from deep_to_shallow.loop import train_epoch, train_shrunk_model
from deep_to_shallow.shrink import build_shrunk_model
from deep_to_shallow.utils import AverageMeter

from conftest import SHIPPED_CONFIGS, input_size, load_shipped_config, reference_for

# the architectures whose replacement layer is *not* a plain nn.Conv2d, so a
# gradient step through them exercises a different path
NON_CONV_REPLACEMENTS = ('cifar_mobilenet', 'imagenet_swin')


def _training_pieces(config, device):
    setup = build_shrunk_model(config, device)
    loaders = get_dataloaders(config, size_train_set=0.9, transform_train=True)
    criterion = build_criterion(config)
    trainable = setup.trainable_parameters()
    optimizer = build_optimizer(config, trainable)
    schedulers = build_schedulers(config, optimizer, steps_per_epoch=len(loaders.train))
    return setup, loaders, criterion, optimizer, schedulers, trainable


def test_frozen_parameters_do_not_move(resnet_config, device):
    setup, loaders, criterion, optimizer, schedulers, trainable = _training_pieces(
        resnet_config, device)

    trainable_ids = {id(p) for p in trainable}
    frozen_before = {name: p.detach().clone()
                     for name, p in setup.shrunk.named_parameters()
                     if id(p) not in trainable_ids}
    merged_before = [p.detach().clone() for p in trainable]

    train_epoch(setup, loaders.train, criterion, optimizer, schedulers, trainable,
                None, resnet_config, 0, device)

    for name, before in frozen_before.items():
        after = dict(setup.shrunk.named_parameters())[name]
        assert torch.equal(before, after), f'frozen parameter {name} moved'

    assert any(not torch.equal(before, after)
               for before, after in zip(merged_before, trainable)), \
        'no merged parameter moved - nothing was optimized'


def test_the_reference_does_not_move(resnet_config, device):
    setup, loaders, criterion, optimizer, schedulers, trainable = _training_pieces(
        resnet_config, device)
    before = {name: p.detach().clone() for name, p in setup.reference.named_parameters()}

    train_epoch(setup, loaders.train, criterion, optimizer, schedulers, trainable,
                None, resnet_config, 0, device)

    for name, param in setup.reference.named_parameters():
        assert torch.equal(before[name], param), f'Reference parameter {name} moved'


def test_training_reduces_the_loss(resnet_config, device):
    """Many steps at a high learning rate should lower the training objective."""
    resnet_config.lr = 0.05
    resnet_config.fake_num_samples = 32
    setup, loaders, criterion, optimizer, schedulers, trainable = _training_pieces(
        resnet_config, device)

    def epoch_loss():
        setup.reference.eval()
        setup.shrunk.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for imgs, gt in loaders.train:
                reference_logits = setup.reference(imgs)
                preds = setup.shrunk(imgs)
                total += float(criterion(preds, reference_logits,
                                         torch.softmax(reference_logits, dim=1), gt,
                                         setup.reference_amaps(), setup.shrunk_amaps()))
                count += 1
        return total / count

    before = epoch_loss()
    for epoch in range(5):
        train_epoch(setup, loaders.train, criterion, optimizer, schedulers, trainable,
                    None, resnet_config, epoch, device)
    after = epoch_loss()

    assert after < before, f'loss did not decrease: {before:.4f} -> {after:.4f}'


def test_validate_returns_every_requested_metric(resnet_config, device):
    setup = build_shrunk_model(resnet_config, device)
    loaders = get_dataloaders(resnet_config, size_train_set=0.9, transform_train=True)

    metrics = validate_shrunk(setup, loaders.val, resnet_config, 'val', None, 0, device)

    assert set(metrics) == {f'val/{name}' for name in resnet_config.metric_names}
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in metrics.values())
    assert resnet_config.monitor_metric in metrics, \
        'monitor_metric must be among the computed metrics or checkpointing fails'


def test_a_full_run_actually_decays_the_learning_rate(resnet_config, device, monkeypatch):
    """The composition, not the mechanism.

    tests/test_schedulers.py covers Schedulers in isolation. The regression it
    guards against lived in how the training loop drives it, so this asserts the
    rate a real run ends on.
    """
    resnet_config.num_epochs = 4
    resnet_config.scheduler_name = 'StepLR'
    resnet_config.sch_step = 1
    resnet_config.sch_gamma = 0.5
    resnet_config.nbr_warmup_batches = 0
    resnet_config.test_each_nbr_epochs = 0

    seen = {}
    real_build = build_schedulers

    def capture(config, optimizer, steps_per_epoch):
        schedulers = real_build(config, optimizer, steps_per_epoch)
        seen['optimizer'] = optimizer
        return schedulers

    monkeypatch.setattr('deep_to_shallow.loop.build_schedulers', capture)

    setup = build_shrunk_model(resnet_config, device)
    train_shrunk_model(setup, resnet_config, device, logger=None)

    final_lr = seen['optimizer'].param_groups[0]['lr']
    expected = float(resnet_config.lr) * resnet_config.sch_gamma ** resnet_config.num_epochs
    assert final_lr == pytest.approx(expected), (
        f'after {resnet_config.num_epochs} epochs at gamma={resnet_config.sch_gamma} the rate '
        f'should be {expected:g}, got {final_lr:g}')


def test_a_full_run_writes_checkpoints(resnet_config, device, tmp_path):
    resnet_config.num_epochs = 2
    resnet_config.k_ckpts = 1
    setup = build_shrunk_model(resnet_config, device)

    train_shrunk_model(setup, resnet_config, device, logger=None)

    written = sorted(p.name for p in (tmp_path / 'ckpts').rglob('*'))
    assert any(name.startswith('checkpoint_last_epoch_') for name in written)
    assert 'config.yaml' in written


@pytest.fixture(params=NON_CONV_REPLACEMENTS, ids=NON_CONV_REPLACEMENTS)
def non_conv_config(request, tmp_path):
    """A trainable config for MobileNetv2 and Swin, over generated data.

    Both were covered for *building* but never for a gradient step, so nothing
    tested backpropagating through a DepthSeparableConv or a merged Swin Linear.
    """
    name = request.param
    spec = SHIPPED_CONFIGS[name]
    config = load_shipped_config(name)

    checkpoint_path = tmp_path / f'{name}_reference'
    torch.save(reference_for(spec), checkpoint_path)

    config.checkpoint_path = str(checkpoint_path)
    config.dataset_name = 'FAKE'
    config.fake_num_samples = 8
    config.fake_image_size = input_size(spec)
    config.fake_num_classes = spec['num_classes']
    config.batch_size = 4
    config.workers = 0
    config.pin_memory = False
    config.num_epochs = 1
    config.saving_path = str(tmp_path / 'ckpts')
    return config


def test_a_gradient_step_moves_only_the_merged_layer(non_conv_config, device):
    """Covers DepthSeparableConv and the merged Swin Linear, not just Conv2d."""
    setup, loaders, criterion, optimizer, schedulers, trainable = _training_pieces(
        non_conv_config, device)

    trainable_ids = {id(p) for p in trainable}
    frozen_before = {name: p.detach().clone()
                     for name, p in setup.shrunk.named_parameters()
                     if id(p) not in trainable_ids}
    merged_before = [p.detach().clone() for p in trainable]

    train_epoch(setup, loaders.train, criterion, optimizer, schedulers, trainable,
                None, non_conv_config, 0, device)

    for name, before in frozen_before.items():
        assert torch.equal(before, dict(setup.shrunk.named_parameters())[name]), name

    assert any(not torch.equal(before, after)
               for before, after in zip(merged_before, trainable)), \
        'no merged parameter moved - nothing was optimized'


def test_the_loss_meter_does_not_retain_a_graph():
    """A graph-attached running sum would keep an epoch of autograd nodes alive."""
    meter = AverageMeter(name='test', logger=None)
    x = torch.ones(1, requires_grad=True)

    for _ in range(3):
        meter.update((x * 2).sum(), n=1)

    assert not meter.sum.requires_grad
    assert not meter.avg.requires_grad
