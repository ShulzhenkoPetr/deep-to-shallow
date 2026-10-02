"""Every shipped config must build a Shrunk model, and train only merged layers."""
import pytest
import torch
from torch import nn

from deep_to_shallow.shrink import build_shrunk_model
from deep_to_shallow.shrink.base import freeze_mode, merged_padding

from conftest import input_size


def test_shipped_config_builds(shipped_config, device):
    config, _ = shipped_config
    setup = build_shrunk_model(config, device)

    assert setup.merged_blocks, 'no layers were merged'
    assert setup.reference is not setup.shrunk


def test_only_merged_layers_are_trainable(shipped_config, device):
    config, _ = shipped_config
    setup = build_shrunk_model(config, device)

    trainable = setup.trainable_parameters()
    assert trainable, 'nothing to optimize'

    # the Reference is frozen in full, under every freeze mode
    assert not any(p.requires_grad for p in setup.reference.parameters())

    if freeze_mode(config) == 'none':
        # a Figure 3 baseline: the whole Shrunk model trains, deliberately
        assert len(trainable) > len(
            [p for block in setup.merged_blocks for p in block.layer.parameters()])
        return

    setup.check_only_merged_layers_train()          # raises if anything else trains

    merged_ids = {id(p) for block in setup.merged_blocks for p in block.layer.parameters()}
    assert {id(p) for p in trainable} == merged_ids


def test_the_reference_is_left_alone(shipped_config, device):
    """Building the Shrunk model must not change what the Reference computes."""
    config, spec = shipped_config
    reference_before = torch.load(config.checkpoint_path, weights_only=False).eval()

    setup = build_shrunk_model(config, device)
    setup.reference.eval()

    x = torch.randn(2, 3, *(input_size(spec),) * 2)
    with torch.no_grad():
        assert torch.allclose(setup.reference(x), reference_before(x), atol=1e-5)


def test_shrunk_model_runs_and_keeps_its_output_shape(shipped_config, device):
    config, spec = shipped_config
    setup = build_shrunk_model(config, device)
    setup.shrunk.eval()
    setup.reference.eval()

    x = torch.randn(2, 3, *(input_size(spec),) * 2)
    with torch.no_grad():
        shrunk_out = setup.shrunk(x)
        reference_out = setup.reference(x)

    assert shrunk_out.shape == reference_out.shape
    assert torch.isfinite(shrunk_out).all()


def test_amap_probes_are_paired(shipped_config, device):
    config, spec = shipped_config
    setup = build_shrunk_model(config, device)

    if not config.is_with_AMap_loss:
        assert not setup.amap_pairs
        return

    assert len(setup.amap_pairs) == len(setup.merged_blocks)

    setup.reference.eval()
    setup.shrunk.eval()
    x = torch.randn(2, 3, *(input_size(spec),) * 2)
    with torch.no_grad():
        setup.reference(x)
        setup.shrunk(x)

    # Eq. 3 subtracts these elementwise, so they have to be the same shape
    for reference_map, shrunk_map in zip(setup.reference_amaps(), setup.shrunk_amaps()):
        assert reference_map.shape == shrunk_map.shape


def test_merged_layer_is_shrunk_relative_to_the_block(resnet_config, device):
    """The point of the method: the replacement holds fewer parameters."""
    setup = build_shrunk_model(resnet_config, device)

    reference_block = getattr(setup.reference, f'layer{resnet_config.layer_nbr}')[
        resnet_config.block_nbr]
    original = sum(p.numel() for p in reference_block.parameters())
    merged = sum(p.numel() for p in setup.merged_blocks[0].layer.parameters())

    assert merged < original


# --- Bottleneck blocks (ResNet-50, Table 2) ---------------------------------

def _bottleneck_config(resnet_config, tmp_path, kernel_size=1, blocks=((3, 1),)):
    from deep_to_shallow.synthetic import linearized_bottleneck_resnet

    checkpoint_path = tmp_path / 'bottleneck_reference'
    torch.save(linearized_bottleneck_resnet(blocks=blocks, layers=(1, 1, 3, 1)),
               checkpoint_path)

    resnet_config.checkpoint_path = str(checkpoint_path)
    resnet_config.layer_nbr = [layer for layer, _ in blocks]
    resnet_config.block_nbr = [block for _, block in blocks]
    resnet_config.kernel_size = kernel_size
    return resnet_config


def test_a_bottleneck_block_merges_into_one_convolution(resnet_config, tmp_path, device):
    """Table 2's ResNet-50 row: three convolutions collapse into one.

    The merge target is conv1.in_channels -> conv3.out_channels, not
    conv2.out_channels - the narrow middle is what is being removed.
    """
    config = _bottleneck_config(resnet_config, tmp_path)
    reference_block = torch.load(config.checkpoint_path, weights_only=False).layer3[1]

    setup = build_shrunk_model(config, device)
    merged = setup.merged_blocks[0].layer

    assert merged.in_channels == reference_block.conv1.in_channels
    assert merged.out_channels == reference_block.conv3.out_channels
    assert merged.out_channels != reference_block.conv2.out_channels, 'test premise'


def test_the_merged_bottleneck_runs_and_keeps_the_models_output_shape(resnet_config,
                                                                     tmp_path, device):
    config = _bottleneck_config(resnet_config, tmp_path, blocks=((3, 1), (3, 2)))
    setup = build_shrunk_model(config, device)
    setup.shrunk.eval()
    setup.reference.eval()

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        shrunk_out, reference_out = setup.shrunk(x), setup.reference(x)

    assert len(setup.merged_blocks) == 2
    assert shrunk_out.shape == reference_out.shape
    assert torch.isfinite(shrunk_out).all()
    setup.check_only_merged_layers_train()


def test_the_merged_bottleneck_drops_the_trailing_relu_the_reference_dropped(
        resnet_config, tmp_path, device):
    """Bottleneck's `relu` is one module used at three positions.

    Linearizing it removes the post-residual activation too, so a replacement
    that added a ReLU back would compute something the Reference does not. The
    trailing activation is read off the block rather than assumed.
    """
    config = _bottleneck_config(resnet_config, tmp_path)
    setup = build_shrunk_model(config, device)

    block = setup.shrunk.layer3[1]
    block = block.block if hasattr(block, 'block') else block      # unwrap the AMap probe
    assert isinstance(block.relu, nn.Identity)


def test_a_bottleneck_replacement_that_grows_the_block_warns(resnet_config,
                                                             tmp_path, device):
    """kernel_size 3 across a Bottleneck's full width is ~5x the block it replaces."""
    config = _bottleneck_config(resnet_config, tmp_path, kernel_size=3)

    with pytest.warns(UserWarning, match='parameters against'):
        build_shrunk_model(config, device)


# --- downsample_mode --------------------------------------------------------

def _downsampling_block_config(resnet_config, tmp_path, mode):
    from deep_to_shallow.synthetic import linearized_resnet

    checkpoint_path = tmp_path / f'downsampling_reference_{mode}'
    torch.save(linearized_resnet(blocks=((2, 0),)), checkpoint_path)

    resnet_config.checkpoint_path = str(checkpoint_path)
    resnet_config.layer_nbr, resnet_config.block_nbr = 2, 0     # layer2[0] strides
    resnet_config.downsample_mode = mode
    return resnet_config


@pytest.mark.parametrize('mode, expected_stride', [('pool', 1), ('stride', 2)])
def test_downsample_mode_selects_where_the_reduction_happens(resnet_config, tmp_path,
                                                             device, mode, expected_stride):
    """Same output shape either way; different operator, and different cost."""
    config = _downsampling_block_config(resnet_config, tmp_path, mode)
    setup = build_shrunk_model(config, device)
    setup.shrunk.eval()
    setup.reference.eval()

    assert setup.merged_blocks[0].layer.stride[0] == expected_stride

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert setup.shrunk(x).shape == setup.reference(x).shape


def test_an_unknown_downsample_mode_is_refused(resnet_config, tmp_path, device):
    config = _downsampling_block_config(resnet_config, tmp_path, 'average')

    with pytest.raises(ValueError, match='downsample_mode'):
        build_shrunk_model(config, device)


# --- freeze -----------------------------------------------------------------

def test_freeze_none_makes_the_whole_shrunk_model_trainable(resnet_config, device):
    """Figure 3's baselines. The Reference stays frozen: it is the supervision."""
    resnet_config.freeze = 'none'
    setup = build_shrunk_model(resnet_config, device)

    assert all(p.requires_grad for p in setup.shrunk.parameters())
    assert not any(p.requires_grad for p in setup.reference.parameters())

    # and the paper's assertion correctly refuses to call this the method
    with pytest.raises(ValueError, match='outside the merged layers'):
        setup.check_only_merged_layers_train()


def test_freeze_merged_is_the_default_and_is_asserted(resnet_config, device):
    assert 'freeze' not in resnet_config or resnet_config.freeze == 'merged'
    setup = build_shrunk_model(resnet_config, device)

    trainable = {name for name, p in setup.shrunk.named_parameters() if p.requires_grad}
    merged_ids = {id(p) for block in setup.merged_blocks for p in block.layer.parameters()}
    assert len(trainable) == len(merged_ids)


def test_an_unknown_freeze_mode_is_refused(resnet_config, device):
    resnet_config.freeze = 'all'

    with pytest.raises(ValueError, match='freeze'):
        build_shrunk_model(resnet_config, device)


# --- MobileNetv2 ------------------------------------------------------------

MERGE_SITES = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (17, 0), (17, 1)]


def _mobilenet_config(tmp_path, block_idx, conv_idx, with_amaps=False):
    from deep_to_shallow.synthetic import linearized_mobilenet
    from conftest import load_shipped_config

    config = load_shipped_config('cifar_mobilenet')
    checkpoint_path = tmp_path / 'reference'
    torch.save(linearized_mobilenet(blocks=((block_idx, conv_idx),)), checkpoint_path)

    config.checkpoint_path = str(checkpoint_path)
    config.identity_i = [[block_idx, conv_idx]]
    config.is_with_AMap_loss = with_amaps
    if with_amaps:
        config.criterion_name = 'AMapTempLoss'
        config.metric_names = ['avg_GT_Acc', 'avg_L1_AMap_difference']
    return config


@pytest.mark.parametrize('block_idx, conv_idx', MERGE_SITES)
def test_the_merge_keeps_the_blocks_output_batchnorm(tmp_path, device, block_idx, conv_idx):
    """The output BN is not part of what is merged, so it has to survive.

    Dropping it left the block's output shape intact while changing its scale by
    around a quarter - invisible until the activation-alignment term is on.
    """
    from deep_to_shallow.shrink.mobilenet import _unwrap

    config = _mobilenet_config(tmp_path, block_idx, conv_idx)
    setup = build_shrunk_model(config, device)

    _, reference_inner = _unwrap(torch.load(config.checkpoint_path,
                                            weights_only=False).features[block_idx])
    _, shrunk_inner = _unwrap(setup.shrunk.features[block_idx])

    assert isinstance(reference_inner[-1], nn.BatchNorm2d), 'test premise'
    assert isinstance(shrunk_inner[-1], nn.BatchNorm2d), (
        f'features[{block_idx}] c{conv_idx} replacement ends in '
        f'{type(shrunk_inner[-1]).__name__}, dropping the block output BatchNorm')


@pytest.mark.parametrize('block_idx, conv_idx', MERGE_SITES)
def test_the_kept_batchnorm_carries_the_references_statistics(tmp_path, device,
                                                              block_idx, conv_idx):
    """It has to be the Reference's BatchNorm, not a fresh one.

    A freshly built BatchNorm is the identity in eval mode (weight 1, bias 0,
    running mean 0, variance 1), so on an untrained model a substituted one
    would pass any output-statistics check while throwing away what a trained
    Reference had learned. Compare the parameters instead.
    """
    from deep_to_shallow.shrink.mobilenet import _unwrap

    config = _mobilenet_config(tmp_path, block_idx, conv_idx)

    # give the block's output BatchNorm the kind of statistics training produces
    reference = torch.load(config.checkpoint_path, weights_only=False)
    _, reference_inner = _unwrap(reference.features[block_idx])
    output_bn = reference_inner[-1]
    torch.manual_seed(0)
    output_bn.weight.data.normal_(1.0, 0.3)
    output_bn.bias.data.normal_(0.0, 0.3)
    output_bn.running_mean.normal_(0.0, 0.5)
    output_bn.running_var.uniform_(0.5, 2.0)
    torch.save(reference, config.checkpoint_path)

    setup = build_shrunk_model(config, device)
    _, shrunk_inner = _unwrap(setup.shrunk.features[block_idx])
    kept = shrunk_inner[-1]

    for name in ('weight', 'bias', 'running_mean', 'running_var'):
        assert torch.equal(getattr(kept, name), getattr(output_bn, name)), (
            f'{name} of the output BatchNorm was not carried across at '
            f'features[{block_idx}] c{conv_idx}')


def test_dropping_the_output_batchnorm_would_be_visible(tmp_path, device):
    """The guard is worth having: a trained BatchNorm changes the block's output.

    Establishes that the previous two tests are not vacuous - remove the kept
    BatchNorm and the block computes something measurably different.
    """
    from deep_to_shallow.shrink.mobilenet import _unwrap

    config = _mobilenet_config(tmp_path, 3, 1)
    reference = torch.load(config.checkpoint_path, weights_only=False)
    _, reference_inner = _unwrap(reference.features[3])
    output_bn = reference_inner[-1]
    torch.manual_seed(0)
    output_bn.weight.data.normal_(1.0, 0.3)
    output_bn.bias.data.normal_(0.0, 0.3)
    output_bn.running_mean.normal_(0.0, 0.5)
    output_bn.running_var.uniform_(0.5, 2.0)
    torch.save(reference, config.checkpoint_path)

    setup = build_shrunk_model(config, device)
    setup.shrunk.eval()
    block = setup.shrunk.features[3]

    stem = nn.Sequential(*list(reference.features.children())[:3]).eval()
    with torch.no_grad():
        activations = stem(torch.randn(8, 3, 32, 32))
        with_bn = block(activations)

        # the same block with its trailing BatchNorm replaced by an identity
        inner = block.block if hasattr(block, 'block') else block
        inner[len(inner) - 1] = nn.Identity()
        without_bn = block(activations)

    assert (with_bn - without_bn).abs().mean() > 0.05, (
        'the kept BatchNorm makes no difference, so these tests prove nothing')


def test_mobilenet_supports_activation_map_supervision(tmp_path, device):
    """Eq. 3 works here: the merge preserves the block's output shape."""
    config = _mobilenet_config(tmp_path, 3, 1, with_amaps=True)
    setup = build_shrunk_model(config, device)

    assert len(setup.amap_pairs) == len(setup.merged_blocks) == 1

    setup.reference.eval()
    setup.shrunk.eval()
    with torch.no_grad():
        setup.reference(torch.randn(4, 3, 32, 32))
        setup.shrunk(torch.randn(4, 3, 32, 32))

    for reference_map, shrunk_map in zip(setup.reference_amaps(), setup.shrunk_amaps()):
        assert reference_map.shape == shrunk_map.shape

    assert not any(p.requires_grad for p in setup.reference.parameters())
    setup.check_only_merged_layers_train()


def test_mobilenet_without_amap_loss_creates_no_probes(tmp_path, device):
    setup = build_shrunk_model(_mobilenet_config(tmp_path, 3, 1), device)
    assert setup.amap_pairs == []


@pytest.mark.parametrize('kernel_size, expected', [(1, 0), (3, 1), (5, 2), (7, 3)])
def test_padding_preserves_spatial_dimensions(kernel_size, expected):
    assert merged_padding(kernel_size) == expected

    conv = nn.Conv2d(4, 4, kernel_size, padding=merged_padding(kernel_size))
    x = torch.randn(1, 4, 16, 16)
    assert conv(x).shape[-2:] == x.shape[-2:]


def test_even_kernel_is_refused():
    with pytest.raises(ValueError, match='odd'):
        merged_padding(4)


def test_unknown_model_name_is_refused(resnet_config, device):
    resnet_config.model_name = 'AlexNet'
    with pytest.raises(NotImplementedError, match='AlexNet'):
        build_shrunk_model(resnet_config, device)
