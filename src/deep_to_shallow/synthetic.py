"""Synthetic linearized Reference models.

Every shipped config points at a real checkpoint produced elsewhere (by EASIER
or a similar layer-collapse method), which makes the repo impossible to run -
or test - without first obtaining one. The builders here stand in for that:
they produce a model of the right shape with the right activations replaced by
``nn.Identity``, which is all ``deep_to_shallow.shrink`` actually requires of a
Reference.

They are *not* trained. Use them for the smoke config, for tests, and to check
an install - never to produce a number.
"""
from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn

from deep_to_shallow.cifar10_models.mobilenetv2 import MobileNetV2
from deep_to_shallow.cifar10_models.vgg import cfgs as VGG_CFGS, make_layers
from deep_to_shallow.cifar10_models.vgg import VGG
from deep_to_shallow.models.ResNet import BasicBlock, Bottleneck, ResNet


def linearized_resnet(blocks: Sequence[Tuple[int, int]] = ((2, 1),),
                      layers: Sequence[int] = (2, 2, 2, 2),
                      num_classes: int = 10,
                      block_type=BasicBlock,
                      seed: int = 0) -> nn.Module:
    """A ResNet whose ``relu1`` is an Identity in each named (layer, block)."""
    torch.manual_seed(seed)
    model = ResNet(block_type, list(layers), num_classes=num_classes)

    for layer_nbr, block_nbr in blocks:
        getattr(model, f'layer{layer_nbr}')[block_nbr].relu1 = nn.Identity()

    return model.eval()


class _SingleLayerHolder(nn.Module):
    """Exposes one block as ``layer1[0]``, which is all get_analytical_conv reads."""

    def __init__(self, block):
        super().__init__()
        self.layer1 = nn.ModuleList([block])


def zero_padding_block(in_channels: int = 8, out_channels: int = 8,
                       seed: int = 0) -> nn.Module:
    """A linearized BasicBlock whose conv2 uses zero padding, in a holder module.

    This is the configuration where a closed-form merge exists (paper
    subsection 3.1). It is deliberately *not* wrapped in a whole ResNet: with
    conv2 unpadded the block's own residual add would be a shape mismatch, so
    such a block never appears inside a runnable ResNet-18. It exists to be
    merged, not to be run - which is exactly what get_analytical_conv does
    with it.
    """
    torch.manual_seed(seed)
    block = BasicBlock(in_channels, out_channels)
    block.relu1 = nn.Identity()
    block.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                            padding=0, bias=False)
    return _SingleLayerHolder(block).eval()


def linearized_bottleneck_resnet(blocks: Sequence[Tuple[int, int]] = ((2, 1),),
                                 layers: Sequence[int] = (3, 4, 6, 3),
                                 num_classes: int = 10, seed: int = 0) -> nn.Module:
    """A Bottleneck ResNet with the named blocks' activations linearized.

    ``Bottleneck`` applies one shared ``relu`` module at three positions - after
    bn1, after bn2, and after the residual add - so replacing it with an
    Identity linearizes all three at once. That is what a layer-collapse method
    operating on this class does, and what ``shrink/resnet.py`` reads: both
    internal activations are gone (so the three convolutions may be merged into
    one) and so is the trailing one (so the replacement block has no trailing
    ReLU either).

    ``layers`` defaults to ResNet-50's ``[3, 4, 6, 3]``, the Table 2 row.
    """
    torch.manual_seed(seed)
    model = ResNet(Bottleneck, list(layers), num_classes=num_classes)
    for layer_nbr, block_nbr in blocks:
        getattr(model, f'layer{layer_nbr}')[block_nbr].relu = nn.Identity()
    return model.eval()


def linearized_vgg(identity_positions: Sequence[int] = (2,),
                   cfg: str = 'B', num_classes: int = 10,
                   seed: int = 0) -> nn.Module:
    """A VGG whose features[i] is an Identity at each given position.

    ``build_vgg`` expects each position to name the activation of a
    ``[conv, bn, act, conv]`` run, so the positions have to fall on ReLUs that
    are followed by another convolution rather than by a pooling layer.
    ``cfg`` selects a torchvision VGG plan: 'A' = VGG-11, 'B' = VGG-13,
    'D' = VGG-16, 'E' = VGG-19.
    """
    torch.manual_seed(seed)
    model = VGG(make_layers(VGG_CFGS[cfg], batch_norm=True),
                num_classes=num_classes, init_weights=True)

    features = list(model.features.children())
    for position in identity_positions:
        if not isinstance(features[position], nn.ReLU):
            raise ValueError(
                f"features[{position}] of {cfg} is a {type(features[position]).__name__}, "
                "not the activation of a [conv, bn, act, conv] run")
        features[position] = nn.Identity()
    model.features = nn.Sequential(*features)

    return model.eval()


def linearized_mobilenet(blocks: Sequence[Tuple[int, int]] = ((4, 0),),
                         num_classes: int = 10, seed: int = 0) -> nn.Module:
    """A MobileNetv2 whose InvertedResidual activations are Identity where named.

    Each ``(block index, conv index)`` pair names the same position
    ``config.identity_i`` does: ``conv_idx`` is the first of the two entries
    being collapsed, so the activation that is linearized is the one ending it.
    """
    torch.manual_seed(seed)
    model = MobileNetV2(num_classes=num_classes)

    for block_idx, conv_idx in blocks:
        inner = list(model.features[block_idx].conv.children())
        leading = inner[conv_idx]
        if not isinstance(leading, nn.Sequential) or len(leading) < 3:
            raise ValueError(
                f"features[{block_idx}].conv[{conv_idx}] is a {type(leading).__name__}, not "
                "the ConvBNReLU whose activation this would linearize")
        leading[len(leading) - 1] = nn.Identity()

    return model.eval()


# torchvision's swin_t geometry, the shape configs/hydra/imagenet_swin.yaml
# assumes. The tests build something far smaller with the same layout.
SWIN_T = dict(patch_size=[4, 4], embed_dim=96, depths=[2, 2, 6, 2],
              num_heads=[3, 6, 12, 24], window_size=[7, 7])
SWIN_TINY = dict(patch_size=[4, 4], embed_dim=24, depths=[1, 1],
                 num_heads=[2, 2], window_size=[7, 7])


def linearized_swin(layer_i: int = 1, block_i: int = 0, num_classes: int = 1000,
                    geometry: Optional[dict] = None, seed: int = 0) -> nn.Module:
    """A Swin transformer whose selected block has a linearized MLP activation.

    Built with torchvision's ``SwinTransformer``, which is the layout
    ``shrink/swin.py`` expects: ``features[layer][block].mlp`` is
    ``[Linear, activation, Dropout, Linear, Dropout]``.

    ``geometry`` defaults to ``SWIN_T``. Pass ``SWIN_TINY`` for a 0.04M-parameter
    model with the same structure - swin_t is 28M, which is slow to build and
    large to write to disk once per test.
    """
    from torchvision.models.swin_transformer import SwinTransformer   # heavy import

    torch.manual_seed(seed)
    model = SwinTransformer(num_classes=num_classes, **(geometry or SWIN_T))

    block = list(list(model.features.children())[layer_i].children())[block_i]
    block.mlp[1] = nn.Identity()

    return model.eval()


def relu_positions_followed_by_conv(model: nn.Module) -> List[int]:
    """Positions in ``model.features`` that build_vgg would accept as identity_i."""
    features = list(model.features.children())
    return [i for i, module in enumerate(features)
            if isinstance(module, (nn.ReLU, nn.Identity))
            and i >= 2
            and isinstance(features[i - 2], nn.Conv2d)
            and i + 1 < len(features) and isinstance(features[i + 1], nn.Conv2d)]
