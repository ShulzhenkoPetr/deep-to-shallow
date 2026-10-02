"""Shrinking Swin Transformer blocks.

The two-layer MLP of the selected block collapses into a single trainable
Linear layer once the activation between them has been linearized - the fully
connected case of paper subsection 3.2, where merging is exact.
"""
from typing import Dict, List, Tuple

from torch import nn

from deep_to_shallow.shrink.base import MergedBlock, check_linearized

# torchvision's SwinTransformerBlock.mlp is [Linear, activation, Dropout,
# Linear, Dropout]; the activation between the two Linears is at index 1
MLP_ACTIVATION_I = 1
MLP_SECOND_LINEAR_I = 3


def _block_at(model: nn.Module, layer_i: int, block_i: int):
    return list(list(model.features.children())[layer_i].children())[block_i]


def _check_mlp(block, layer_i: int, block_i: int) -> None:
    """Verifies the block's MLP is the two-Linear stack with a linearized middle.

    Merging the MLP into one Linear is exact only because the activation between
    the two Linears became an identity (paper subsection 3.2). Nothing else in
    the block is touched, so this is the whole precondition.
    """
    where = f'features[{layer_i}][{block_i}]'
    mlp = getattr(block, 'mlp', None)

    if mlp is None:
        raise ValueError(
            f"{where} is a {type(block).__name__} with no 'mlp'; this builder merges the "
            "two-layer MLP of a Swin transformer block")

    try:
        first, activation, second = (mlp[0], mlp[MLP_ACTIVATION_I], mlp[MLP_SECOND_LINEAR_I])
    except (IndexError, TypeError):
        raise ValueError(
            f"{where}.mlp has {len(mlp) if hasattr(mlp, '__len__') else '?'} entries; this "
            "builder expects torchvision's [Linear, activation, Dropout, Linear, Dropout] "
            "layout") from None

    for name, layer in (('mlp[0]', first), (f'mlp[{MLP_SECOND_LINEAR_I}]', second)):
        if not isinstance(layer, nn.Linear):
            raise ValueError(
                f"{where}.{name} is a {type(layer).__name__}, not a Linear; this builder "
                "expects torchvision's [Linear, activation, Dropout, Linear, Dropout] layout")

    check_linearized(activation, f'{where}.mlp[{MLP_ACTIVATION_I}]')


def build_swin(reference: nn.Module, shrunk: nn.Module, config: Dict, device) -> Tuple[List, List]:
    if getattr(config, 'is_with_AMap_loss', False):
        raise ValueError(
            "is_with_AMap_loss: True is not supported for SwinT - the activation-map term of "
            "Eq. 3 is implemented for ResNet and VGG only, and setting it here would create "
            "no probes and silently do nothing. Set it to False.")

    layer_i, block_i = config.layer_i, config.block_i

    _check_mlp(_block_at(reference, layer_i, block_i), layer_i, block_i)

    block = _block_at(shrunk, layer_i, block_i)
    merged_linear = nn.Linear(
        in_features=block.mlp[0].in_features,
        out_features=block.mlp[MLP_SECOND_LINEAR_I].out_features).to(device)

    # mutating the block is enough - it is still the same object inside
    # shrunk.features, so there is nothing to rebuild
    block.mlp = merged_linear

    # Swin blocks are merged without activation-map supervision
    return [MergedBlock(label=f'l{layer_i}-b{block_i}', layer=merged_linear)], []
