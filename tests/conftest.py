"""Fixtures shared by the test suite.

The tests never touch a real dataset or a real checkpoint: Reference models are
built by ``deep_to_shallow.synthetic`` and saved with ``torch.save(model)``,
which is the format ``build_shrunk_model`` expects.
"""
import pytest
import torch
from omegaconf import OmegaConf

from deep_to_shallow.paths import get_repo_root
from deep_to_shallow.synthetic import (
    SWIN_TINY, linearized_bottleneck_resnet, linearized_mobilenet, linearized_resnet,
    linearized_swin, linearized_vgg,
)

CONFIG_DIR = get_repo_root() / 'configs' / 'hydra'

# Swin's patch-merging stages need a larger input than a CIFAR-sized one; the
# tests that run a forward pass use this per-architecture input size
INPUT_SIZE = {'swin': 64}
DEFAULT_INPUT_SIZE = 32

# every shipped config, and the Reference each one needs
SHIPPED_CONFIGS = {
    'cifar_resnet':    dict(model='resnet', blocks=((2, 1), (3, 1)), num_classes=10),
    'imagenet_resnet': dict(model='resnet', blocks=((2, 1),), num_classes=1000),
    # ResNet-50's Bottleneck blocks (Table 2). Built with one block per stage
    # except the merged one, and 10 classes rather than 1000: the fixture is
    # saved to disk once per test that uses it, and the real geometry is 25M
    # parameters. What is under test is the block *shape*, which is unchanged.
    'imagenet_resnet50': dict(model='bottleneck', blocks=((3, 1), (3, 2)),
                              layers=(1, 1, 3, 1), num_classes=10),
    'pacs_resnet':     dict(model='resnet', blocks=((1, 1),), num_classes=7),
    'vlcs_resnet':     dict(model='resnet', blocks=((2, 1),), num_classes=5),
    'tinet_resnet':    dict(model='resnet', blocks=((4, 1),), num_classes=200),
    'cifar_vgg':       dict(model='vgg', identity_positions=(2,), num_classes=10),
    'cifar_mobilenet': dict(model='mobilenet', blocks=((4, 0),), num_classes=10),
    'imagenet_swin':   dict(model='swin', layer_i=1, block_i=0, num_classes=10),
    'smoke':           dict(model='resnet', blocks=((2, 1),), num_classes=10),
    # Figure 3's four training strategies. The fourth is cifar_resnet itself,
    # which is the point: same architecture, same Reference, different strategy.
    'fig3_full_train_ce': dict(model='resnet', blocks=((2, 1), (3, 1)), num_classes=10),
    'fig3_kd':            dict(model='resnet', blocks=((2, 1), (3, 1)), num_classes=10),
    'fig3_kd_amap':       dict(model='resnet', blocks=((2, 1), (3, 1)), num_classes=10),
}


def input_size(spec: dict) -> int:
    return INPUT_SIZE.get(spec['model'], DEFAULT_INPUT_SIZE)


def load_shipped_config(name: str):
    """A shipped config, resolved, with the interpolations expanded."""
    config = OmegaConf.load(CONFIG_DIR / f'{name}.yaml')
    OmegaConf.resolve(config)
    return config


def reference_for(spec: dict):
    """The synthetic Reference model a config spec calls for."""
    model = spec['model']
    if model == 'resnet':
        return linearized_resnet(blocks=spec['blocks'], num_classes=spec['num_classes'])
    if model == 'bottleneck':
        return linearized_bottleneck_resnet(blocks=spec['blocks'], layers=spec['layers'],
                                            num_classes=spec['num_classes'])
    if model == 'vgg':
        return linearized_vgg(identity_positions=spec['identity_positions'],
                              num_classes=spec['num_classes'])
    if model == 'mobilenet':
        return linearized_mobilenet(blocks=spec['blocks'], num_classes=spec['num_classes'])
    if model == 'swin':
        # SWIN_TINY: the same layout as swin_t at 0.04M parameters instead of
        # 28M, so the fixture is quick to build and small to write to disk
        return linearized_swin(layer_i=spec['layer_i'], block_i=spec['block_i'],
                               num_classes=spec['num_classes'], geometry=SWIN_TINY)
    raise ValueError(f'no synthetic Reference for {model!r}')


@pytest.fixture
def device():
    return torch.device('cpu')


@pytest.fixture(params=sorted(SHIPPED_CONFIGS), ids=sorted(SHIPPED_CONFIGS))
def shipped_config(request, tmp_path):
    """(config, spec) for each shipped config, pointed at a synthetic checkpoint.

    Also shrunk to something a CPU can run: tiny batches, two epochs, no
    dataloader workers, and generated data instead of the real dataset.
    """
    name = request.param
    spec = SHIPPED_CONFIGS[name]
    config = load_shipped_config(name)

    checkpoint_path = tmp_path / f'{name}_reference'
    torch.save(reference_for(spec), checkpoint_path)

    config.checkpoint_path = str(checkpoint_path)
    config.dataset_name = 'FAKE'
    config.fake_num_samples = 16
    config.fake_image_size = input_size(spec)
    config.fake_num_classes = spec['num_classes']
    config.batch_size = 4
    config.workers = 0
    config.pin_memory = False
    config.num_epochs = 1
    config.test_each_nbr_epochs = 1
    config.saving_path = str(tmp_path / 'ckpts')

    return config, spec


@pytest.fixture
def resnet_config(tmp_path):
    """A minimal working ResNet config over generated data."""
    config = load_shipped_config('smoke')
    checkpoint_path = tmp_path / 'reference'
    torch.save(linearized_resnet(blocks=((2, 1),)), checkpoint_path)

    config.checkpoint_path = str(checkpoint_path)
    config.fake_num_samples = 16
    config.batch_size = 4
    config.num_epochs = 1
    config.saving_path = str(tmp_path / 'ckpts')
    return config

