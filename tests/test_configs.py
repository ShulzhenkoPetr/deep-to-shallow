"""Checks on the shipped configs themselves, independent of any checkpoint."""
import pytest
from omegaconf import OmegaConf

from deep_to_shallow.datasets import DATASET_NAMES
from deep_to_shallow.evaluate import METRICS
from deep_to_shallow.factories import LOSS_BUILDERS
from deep_to_shallow.losses import get_amap_distance
from deep_to_shallow.shrink import MODEL_BUILDERS
from deep_to_shallow.shrink.base import (
    DOWNSAMPLE_MODES, FREEZE_MODES, downsample_mode, freeze_mode, merged_padding,
)

from conftest import CONFIG_DIR, SHIPPED_CONFIGS, load_shipped_config

# keys that used to restate a fact about the Reference model, or were read by
# nothing at all; a config carrying one again is a config out of date
REMOVED_KEYS = ('is_with_padding', 'student_padding', 'add_relu', 'teacher_am_i',
                'input_size', 'num_train_batches', 'distributed',
                # superseded by the single `init` key; as booleans they encoded a
                # three-way choice, and one combination silently did nothing
                'init_mean', 'init_w_diff_nbr_channels',
                # renamed to the paper's own names (subsection 4.1) so a config
                # can be read against Eq. 4 without a translation table.
                # temp_loss_w is gone outright: it was always 1.0 and Eq. 4 has
                # no weight in that position
                'kd_ce_w', 'gt_ce_w', 'am_loss_w', 'temp_loss_w',
                # only ever mutated the Reference, and would have raised on
                # every config whose layer_nbr is a list
                'change_ReLU_to_identity')

# Every key a shipped config is allowed to set, with what reads it. Enumerated
# rather than inferred: several keys reach the code as ``args.<key>`` inside a
# dataset loader or through ``getattr(config, key, default)``, so a typo or a
# rename leaves no failing import and no failing run - just a silently ignored
# setting and a default doing the work.
KNOWN_KEYS = {
    # identity
    'project_name', 'exp_name', 'iter',
    # data
    'data', 'dataset_name', 'batch_size', 'workers', 'pin_memory',
    'fake_num_samples', 'fake_image_size', 'fake_num_classes',
    # Reference model and which blocks are merged
    'model_name', 'checkpoint_path',
    'layer_nbr', 'block_nbr',            # ResNet
    'identity_i', 'init',                # VGG, MobileNetv2
    'layer_i', 'block_i',                # Swin
    'kernel_size', 'is_with_bn2_in_student', 'is_depthseparableconv', 'downsample_mode',
    # objective (Eq. 4)
    'criterion_name', 'is_with_AMap_loss', 'w_A', 'w_D', 'w_CE', 'T',
    'amap_distance', 'metric_names',
    # optimisation
    'freeze', 'seed', 'deterministic', 'optimizer_name', 'momentum', 'weight_decay',
    'lr', 'scheduler_name', 'sch_step', 'sch_gamma', 'max_lr', 'nbr_warmup_batches',
    'num_epochs',
    # logging and checkpointing
    'track_flops', 'test_each_nbr_epochs', 'monitor_metric', 'saving_path',
    'k_ckpts', 'ckpt_mode',
}

CONFIG_NAMES = sorted(p.stem for p in CONFIG_DIR.glob('*.yaml'))

# the optuna search space is a config too, and was getting none of the checks
# below; it declares no schedule or metrics beyond what objective() supplies,
# so it is checked for the subset that applies
OPTUNA_DIR = CONFIG_DIR.parent / 'optuna'
OPTUNA_NAMES = sorted(p.stem for p in OPTUNA_DIR.glob('*.yaml'))


def load_optuna_config(name: str):
    config = OmegaConf.load(OPTUNA_DIR / f'{name}.yaml')
    OmegaConf.resolve(config)
    return config


def test_every_shipped_config_is_covered_by_the_tests():
    assert set(CONFIG_NAMES) == set(SHIPPED_CONFIGS), (
        'a config was added or renamed without updating SHIPPED_CONFIGS in conftest.py')


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_config_loads_and_resolves(name):
    config = load_shipped_config(name)
    assert config.exp_name and config.project_name


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_no_removed_keys(name):
    config = OmegaConf.load(CONFIG_DIR / f'{name}.yaml')
    present = [key for key in REMOVED_KEYS if key in config]
    assert not present, f'{name}.yaml still sets derived/unused key(s): {present}'


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_no_unknown_keys(name):
    """A key nothing reads is indistinguishable from a key spelled wrong.

    Rejecting only *removed* names caught renames but not typos: several config
    values are read as ``args.<key>`` or through ``getattr(config, key,
    default)``, where a misspelling silently falls back to a default and the run
    completes reporting the setting it was asked for.
    """
    config = OmegaConf.load(CONFIG_DIR / f'{name}.yaml')
    unknown = sorted(set(config) - KNOWN_KEYS)
    assert not unknown, (
        f'{name}.yaml sets {unknown}, which nothing reads. Add it to KNOWN_KEYS in '
        'this test if it is a real key, or fix the spelling.')


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_names_resolve_to_something_implemented(name):
    config = load_shipped_config(name)

    assert config.model_name in MODEL_BUILDERS
    assert config.dataset_name in DATASET_NAMES
    assert config.criterion_name in LOSS_BUILDERS
    for metric_name in config.metric_names:
        assert metric_name in METRICS, f'{name}.yaml requests unknown metric {metric_name}'


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_monitor_metric_is_computed(name):
    """ModelCheckpoint raises mid-run otherwise - after the first full epoch."""
    config = load_shipped_config(name)
    phase, _, metric = config.monitor_metric.partition('/')

    assert phase in ('val', 'test')
    assert metric in config.metric_names, (
        f'{name}.yaml monitors {config.monitor_metric!r}, which metric_names does not compute')


# architectures whose replacement layer has a kernel to choose. MobileNetv2's
# is always a depthwise separable 3x3 and Swin's is a Linear, so neither reads
# kernel_size and neither config sets one.
ARCHITECTURES_WITH_KERNEL_SIZE = ('ResNet', 'VGG')


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_kernel_size_admits_a_shape_preserving_padding(name):
    config = load_shipped_config(name)
    if config.model_name not in ARCHITECTURES_WITH_KERNEL_SIZE:
        assert 'kernel_size' not in config, (
            f'{name}.yaml sets kernel_size, which {config.model_name} does not read')
        return
    assert merged_padding(config.kernel_size) >= 0


@pytest.mark.parametrize('name', OPTUNA_NAMES)
def test_optuna_config_is_valid_too(name):
    config = load_optuna_config(name)

    present = [key for key in REMOVED_KEYS if key in config]
    assert not present, f'{name}.yaml still sets derived/unused key(s): {present}'

    assert config.model_name in MODEL_BUILDERS
    assert config.dataset_name in DATASET_NAMES
    assert config.criterion_name in LOSS_BUILDERS
    for metric_name in config.metric_names:
        assert metric_name in METRICS
    assert config.monitor_metric.partition('/')[2] in config.metric_names
    assert config.mode in ('max', 'min')


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_amap_loss_and_criterion_agree(name):
    """AMapTempLoss reads activation maps, so the probes have to be created."""
    config = load_shipped_config(name)
    if config.criterion_name == 'AMapTempLoss':
        assert config.is_with_AMap_loss, (
            f'{name}.yaml uses AMapTempLoss but does not create activation-map probes')

    if any(METRICS[m][1] == 'amap' for m in config.metric_names):
        assert config.is_with_AMap_loss


# downsample_mode governs how a merged block reaches its residual path's
# resolution. VGG has no residual path, MobileNetv2's builder already carries
# the block's stride, and Swin's replacement is a Linear.
ARCHITECTURES_WITH_DOWNSAMPLE_MODE = ('ResNet',)


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_downsample_mode_is_only_set_where_it_is_read(name):
    config = load_shipped_config(name)
    if config.model_name in ARCHITECTURES_WITH_DOWNSAMPLE_MODE:
        assert downsample_mode(config) in DOWNSAMPLE_MODES
    else:
        assert 'downsample_mode' not in config, (
            f'{name}.yaml sets downsample_mode, which {config.model_name} does not read')


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_freeze_mode_is_valid(name):
    assert freeze_mode(load_shipped_config(name)) in FREEZE_MODES


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_amap_distance_is_only_set_where_it_is_read(name):
    config = load_shipped_config(name)
    if 'amap_distance' not in config:
        return
    assert config.criterion_name == 'AMapTempLoss', (
        f'{name}.yaml sets amap_distance, but only AMapTempLoss reads it')
    assert get_amap_distance(config.amap_distance) is not None


# --- the paper's own numbers ------------------------------------------------

# subsection 4.1: "The following loss weights were used during experiments:
# w_D = 1.97, w_A = 0.14, w_CE = 0.225 (with w_CE = 0.5 for low-accuracy
# models). Fine-tuning was performed using SGD optimizer with momentum 0.9,
# weight decay 6e-4 and with learning rate 1e-2."
PUBLISHED = {'w_D': 1.97, 'w_A': 0.14, 'w_CE': (0.225, 0.5)}
PUBLISHED_SGD = {'momentum': 0.9, 'weight_decay': 6e-4, 'lr': 1e-2}

# imagenet_swin is tuned separately (Adam, its own rate); the Figure 3 baselines
# deliberately weight the objective differently, which is what they compare
NOT_PUBLISHED_WEIGHTS = ('imagenet_swin', 'fig3_full_train_ce', 'smoke')
NOT_PUBLISHED_SCHEDULE = ('imagenet_swin', 'smoke')


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_loss_weights_match_the_paper(name):
    """A weight that is zero is an ablation; a weight that is *different* is a typo."""
    if name in NOT_PUBLISHED_WEIGHTS:
        return
    config = load_shipped_config(name)

    for key, published in PUBLISHED.items():
        value = float(config[key])
        allowed = published if isinstance(published, tuple) else (published,)
        assert value == 0 or value in allowed, (
            f'{name}.yaml sets {key}={value}; subsection 4.1 reports {published} '
            '(0 is allowed - that is an ablation, not a disagreement)')


@pytest.mark.parametrize('name', CONFIG_NAMES)
def test_sgd_hyperparameters_match_the_paper(name):
    if name in NOT_PUBLISHED_SCHEDULE:
        return
    config = load_shipped_config(name)
    if config.optimizer_name != 'SGD':
        return

    for key, published in PUBLISHED_SGD.items():
        assert float(config[key]) == published, (
            f'{name}.yaml sets {key}={config[key]}; subsection 4.1 reports {published}')
