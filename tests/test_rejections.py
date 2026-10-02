"""Configurations that must fail loudly rather than train on meaningless weights.

Each case here is one where the code would otherwise produce a plausible-looking
run: a merge across a live activation, a merge of the wrong layers, a metric
that is never computed. The point of the test is the error, not the recovery.
"""
import pytest
import torch
from torch import nn

from deep_to_shallow.shrink import build_shrunk_model
from deep_to_shallow.shrink.base import check_linearized, is_live_activation
from deep_to_shallow.synthetic import (
    SWIN_TINY, linearized_bottleneck_resnet, linearized_mobilenet,
    linearized_resnet, linearized_swin, linearized_vgg,
)
from deep_to_shallow.utils import ModelCheckpoint, batch_to_device


def _point_at(config, model, tmp_path, name='reference'):
    path = tmp_path / name
    torch.save(model, path)
    config.checkpoint_path = str(path)
    return config


# --- the precondition the whole method rests on ----------------------------

@pytest.mark.parametrize('activation', [nn.ReLU(), nn.GELU(), nn.SiLU(), nn.Sigmoid()])
def test_live_activations_are_recognised(activation):
    assert is_live_activation(activation)
    with pytest.raises(ValueError, match='linearized'):
        check_linearized(activation, 'somewhere')


@pytest.mark.parametrize('activation', [nn.Identity(), None])
def test_linearized_activations_pass(activation):
    check_linearized(activation, 'somewhere')


def test_merging_across_a_live_activation_is_refused(resnet_config, tmp_path, device):
    """The named block was never linearized - merging it approximates nothing."""
    reference = linearized_resnet(blocks=())          # nothing linearized
    _point_at(resnet_config, reference, tmp_path)

    with pytest.raises(ValueError, match='linearized'):
        build_shrunk_model(resnet_config, device)


def test_vgg_off_by_one_identity_is_refused(resnet_config, tmp_path, device):
    """identity_i one position off would dissolve a convolution silently."""
    resnet_config.model_name = 'VGG'
    resnet_config.identity_i = 3                      # the conv after the identity, not the identity
    resnet_config.init = 'none'
    _point_at(resnet_config, linearized_vgg(identity_positions=(2,)), tmp_path)

    with pytest.raises(ValueError, match='mergeable|linearized'):
        build_shrunk_model(resnet_config, device)


def test_vgg_identity_positions_must_ascend(resnet_config, tmp_path, device):
    """Each merge shifts later positions, so the correction assumes sorted input."""
    resnet_config.model_name = 'VGG'
    resnet_config.identity_i = [9, 2]
    resnet_config.init = 'none'
    _point_at(resnet_config, linearized_vgg(identity_positions=(2, 9)), tmp_path)

    with pytest.raises(ValueError, match='ascending'):
        build_shrunk_model(resnet_config, device)


def test_mobilenet_refuses_a_live_activation(resnet_config, tmp_path, device):
    """The block's ReLU6s are still there - the replacement would fit nothing."""
    resnet_config.model_name = 'MobileNetv2'
    resnet_config.is_with_AMap_loss = False
    resnet_config.identity_i = [(4, 0)]
    _point_at(resnet_config, linearized_mobilenet(blocks=()), tmp_path)   # nothing linearized

    with pytest.raises(ValueError, match='ReLU6|linearized'):
        build_shrunk_model(resnet_config, device)


def test_mobilenet_refuses_an_unrecognised_conv_index(resnet_config, tmp_path, device):
    resnet_config.model_name = 'MobileNetv2'
    resnet_config.is_with_AMap_loss = False
    resnet_config.identity_i = [(4, 7)]
    _point_at(resnet_config, linearized_mobilenet(blocks=((4, 0),)), tmp_path)

    with pytest.raises(ValueError, match='mergeable position'):
        build_shrunk_model(resnet_config, device)


def test_mobilenet_refuses_a_flat_identity_i(resnet_config, tmp_path, device):
    """VGG's identity_i is a flat list; MobileNetv2's is pairs. Say so."""
    resnet_config.model_name = 'MobileNetv2'
    resnet_config.is_with_AMap_loss = False
    resnet_config.identity_i = [4, 0]                  # meant one pair
    _point_at(resnet_config, linearized_mobilenet(blocks=((4, 0),)), tmp_path)

    with pytest.raises(ValueError, match=r'\[block, conv\] pair'):
        build_shrunk_model(resnet_config, device)


def test_amap_loss_is_refused_for_swin(resnet_config, tmp_path, device):
    """Swin's 'activation map' is a token sequence; Eq. 3 is not defined for it.

    Accepting the key and creating no probes is the silent case to avoid.
    MobileNetv2 supports it - see test_shrink.py.
    """
    resnet_config.model_name = 'SwinT'
    resnet_config.is_with_AMap_loss = True
    resnet_config.layer_i, resnet_config.block_i = 1, 0
    _point_at(resnet_config, linearized_swin(layer_i=1, block_i=0, geometry=SWIN_TINY), tmp_path)

    with pytest.raises(ValueError, match='is_with_AMap_loss'):
        build_shrunk_model(resnet_config, device)


def test_swin_refuses_a_live_activation(resnet_config, tmp_path, device):
    """Merging the MLP is exact only once the activation between it is gone."""
    resnet_config.model_name = 'SwinT'
    resnet_config.is_with_AMap_loss = False
    resnet_config.layer_i, resnet_config.block_i = 1, 0
    reference = linearized_swin(layer_i=1, block_i=0, geometry=SWIN_TINY)
    list(reference.features[1].children())[0].mlp[1] = nn.GELU()      # put it back
    _point_at(resnet_config, reference, tmp_path)

    with pytest.raises(ValueError, match='GELU|linearized'):
        build_shrunk_model(resnet_config, device)


# --- shapes the ResNet builder cannot merge --------------------------------

def test_a_bottleneck_with_live_activations_is_refused(resnet_config, tmp_path, device):
    """Merging all three convolutions needs *both* internal activations gone.

    A Bottleneck applies one shared `relu` at three positions, so a Reference
    that has been through a layer-collapse method has either all of them or none
    of them. This is the none case: one replacement convolution spanning two
    surviving ReLUs approximates nothing the method's argument covers.
    """
    _point_at(resnet_config, linearized_bottleneck_resnet(blocks=(), layers=(1, 1, 3, 1)),
              tmp_path)
    resnet_config.layer_nbr, resnet_config.block_nbr = 3, 1

    with pytest.raises(ValueError, match='linearized'):
        build_shrunk_model(resnet_config, device)


def test_analytical_merging_still_refuses_a_bottleneck(device):
    """The closed form of subsection 3.1 composes two convolutions, not three.

    Which is the point of the loss-based path: shrink/resnet.py merges this
    block (Table 2's ResNet-50 row), analytical.py cannot.
    """
    from deep_to_shallow.analytical import get_analytical_conv

    reference = linearized_bottleneck_resnet(blocks=((3, 1),), layers=(1, 1, 3, 1))
    with pytest.raises(ValueError, match='third convolution'):
        get_analytical_conv(reference, 3, 1, device)


def test_mismatched_block_indices_are_refused(resnet_config, tmp_path, device):
    resnet_config.layer_nbr = [2, 3]
    resnet_config.block_nbr = [1]
    _point_at(resnet_config, linearized_resnet(blocks=((2, 1), (3, 1))), tmp_path)

    with pytest.raises(ValueError, match='same number of blocks'):
        build_shrunk_model(resnet_config, device)


# --- configs that would train happily on the wrong thing --------------------

def test_amap_metric_without_probes_is_refused(resnet_config, device):
    """Caught at build time, not after kd_train's first full test-set pass."""
    resnet_config.is_with_AMap_loss = False

    with pytest.raises(ValueError, match='activation-alignment|Eq. 3|probes'):
        build_shrunk_model(resnet_config, device)


def test_num_epochs_must_be_at_least_one(resnet_config, device):
    from deep_to_shallow.loop import train_shrunk_model

    setup = build_shrunk_model(resnet_config, device)
    resnet_config.num_epochs = 0

    with pytest.raises(ValueError, match='nothing to train'):
        train_shrunk_model(setup, resnet_config, device, logger=None)


def test_unknown_metric_name_is_refused(resnet_config, device):
    from deep_to_shallow.evaluate import get_metric

    with pytest.raises(NotImplementedError, match='unknown metric'):
        get_metric('avg_something_Acc')


def test_monitor_metric_must_be_computed():
    checkpoint = ModelCheckpoint(monitor='val/not_computed', output_path='/tmp/unused_ckpt')

    with pytest.raises(KeyError, match='not_computed'):
        checkpoint.update({'val/avg_GT_Acc': 0.5}, nn.Linear(1, 1), epoch=0)


def test_checkpoint_mode_must_be_max_or_min():
    with pytest.raises(ValueError, match="'max' or 'min'"):
        ModelCheckpoint(monitor='m', output_path='/tmp/unused_ckpt', mode='best')


def test_unlabelled_batches_are_refused():
    """One unpacking convention: every dataset here yields (images, labels)."""
    config = type('C', (), {'pin_memory': False})()

    with pytest.raises(ValueError, match='images, labels'):
        batch_to_device([torch.randn(2, 3, 8, 8)], config, torch.device('cpu'))
