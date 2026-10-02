"""Building the Shrunk model (Algorithm 1, lines 1-2).

``build_shrunk_model`` loads the linearized Reference model once and deep-copies
it: one copy is frozen and kept as the Reference, the other has each linearized
block replaced by a single trainable layer (GetShrunkModel) while everything
else stays frozen (FreezeCommonLayers).

The copy used to be a second ``torch.load`` of the same file. Unpickling a
checkpoint executes whatever the pickle says to, and the checkpoint is a path
the user supplies - so doing it twice doubled both the I/O and the exposure for
no benefit. See the README's note on ``checkpoint_path``.

The per-architecture surgery lives in one module each, behind MODEL_BUILDERS.
Each builder returns handles to what it created - the replacement layers and
the paired activation-map probes - so the training loop never has to rediscover
them from config indices.
"""
import copy
from typing import Dict

import torch

from deep_to_shallow.utils import freeze_model, set_seed, unfreeze_model

from deep_to_shallow.shrink.base import MergedBlock, ShrunkSetup, as_list, freeze_mode
from deep_to_shallow.shrink.mobilenet import build_mobilenet
from deep_to_shallow.shrink.resnet import build_resnet
from deep_to_shallow.shrink.swin import build_swin
from deep_to_shallow.shrink.vgg import build_vgg

__all__ = ['MergedBlock', 'ShrunkSetup', 'as_list', 'build_shrunk_model', 'MODEL_BUILDERS']

MODEL_BUILDERS = {
    'ResNet': build_resnet,
    'VGG': build_vgg,
    'MobileNetv2': build_mobilenet,
    'SwinT': build_swin,
}


def build_shrunk_model(config: Dict, device=None) -> ShrunkSetup:
    """Builds the frozen Reference model and the trainable Shrunk model."""
    set_seed(config.seed, deterministic=getattr(config, 'deterministic', False))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if config.model_name not in MODEL_BUILDERS:
        raise NotImplementedError(
            f"unsupported model_name {config.model_name!r}; expected one of "
            f"{', '.join(sorted(MODEL_BUILDERS))}")

    reference = torch.load(config.checkpoint_path, weights_only=False).to(device)
    freeze_model(reference)

    shrunk = copy.deepcopy(reference)
    freeze_model(shrunk)

    merged_blocks, amap_pairs = MODEL_BUILDERS[config.model_name](reference, shrunk, config, device)

    if freeze_mode(config) == 'none':
        # Figure 3's baselines train the whole Shrunk model. The Reference is
        # left frozen: it is the supervision signal, not a second student.
        unfreeze_model(shrunk)

    setup = ShrunkSetup(reference=reference, shrunk=shrunk,
                        merged_blocks=merged_blocks, amap_pairs=amap_pairs)
    _check_setup_matches_config(setup, config)

    return setup


def _check_setup_matches_config(setup: ShrunkSetup, config: Dict) -> None:
    """Catches config combinations that would only fail deep into training.

    Lives here, at the end of the build, so it really is the first thing that
    can fail. It used to sit inside train_shrunk_model, which kd_train.py
    reaches only after a full Reference-vs-Shrunk test pass - so on ImageNet the
    error arrived after a 50k-image evaluation.
    """
    from deep_to_shallow.evaluate import get_metric      # avoids a cycle at import time

    needs_amaps = (config.criterion_name == 'AMapTempLoss'
                   or any(get_metric(name)[1] == 'amap' for name in config.metric_names))
    if needs_amaps and not setup.amap_pairs:
        raise ValueError(
            "the activation-alignment term (Eq. 3) is requested - criterion_name is "
            f"{config.criterion_name!r} and metric_names is {list(config.metric_names)} - but no "
            f"activation-map probes were created for model_name {config.model_name!r}. Set "
            "is_with_AMap_loss: True, or switch to criterion_name: 'CompoundTemperatureCE' and "
            "drop the AMap entry from metric_names.")

    if not setup.merged_blocks:
        raise ValueError(
            f"no layers were merged for model_name {config.model_name!r}; check the block "
            "indices in the config (layer_nbr/block_nbr for ResNet, identity_i otherwise)")

    # the paper's claim, checked at build time rather than assumed - except
    # where the config says outright that this run is one of Figure 3's
    # baselines and does not make it
    if freeze_mode(config) == 'merged':
        setup.check_only_merged_layers_train()
