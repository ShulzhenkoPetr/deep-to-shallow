"""Building blocks used to assemble the Shrunk model.

BlockWithRes and DepthSeparableConv are the replacement layers that stand in
for a merged block (paper subsection 3.2); BlockWithAMap exposes the activation
map A needed by the activation-alignment loss (Eq. 3); BlockWithSkip preserves
the residual connection of a MobileNetv2 InvertedResidual block.
"""
from typing import Callable

import torch.nn.functional as F
from torch import nn


class BlockWithRes(nn.Module):
    """A merged conv (+ optional BN/ReLU) that keeps the block's residual path.

    Where the original block downsampled, there are two ways for the
    replacement to reach the residual's resolution, selected by the config key
    ``downsample_mode`` and passed here as ``pool_to_residual``:

    ``pool`` (``pool_to_residual=True``) runs the merged convolution at stride 1
    and applies the spatial reduction afterwards with an adaptive average pool.
    This keeps the replacement layer's configuration independent of where in the
    network it sits, but the convolution then operates at the *input*
    resolution, which costs roughly 4x the multiply-accumulates of an equivalent
    stride-2 convolution.

    ``stride`` (``pool_to_residual=False``) folds the reduction into the
    convolution's own stride, so no pooling is needed and the convolution runs
    at the output resolution. Cheaper, which is what Table 4's argument rests
    on - but a strided convolution is a different operator from a stride-1 one,
    so the two modes do not produce interchangeable numbers.

    The shape agreement is checked rather than assumed: in ``stride`` mode a
    convolution whose stride does not reproduce the residual's spatial size
    would otherwise fail inside the ``+=`` below with a broadcast error that
    names neither the block nor the config key that caused it.
    """

    def __init__(self, conv, bn, add_relu: bool = True, downsample: Callable = None,
                 pool_to_residual: bool = True) -> None:
        super().__init__()

        self.conv = conv
        self.bn = bn
        self.relu = nn.ReLU() if add_relu else nn.Identity()
        self.downsample = downsample
        self.pool_to_residual = pool_to_residual

    def forward(self, x):
        identity = x
        out = self.bn(self.conv(x))
        if self.downsample is not None:
            identity = self.downsample(x)
            if self.pool_to_residual:
                out = F.adaptive_avg_pool2d(out, identity.shape[2:])
            elif out.shape[2:] != identity.shape[2:]:
                raise ValueError(
                    f"the merged convolution produced {tuple(out.shape[2:])} but the "
                    f"residual path produced {tuple(identity.shape[2:])}; with "
                    "downsample_mode: 'stride' the merged layer must reproduce the "
                    "block's spatial reduction on its own. Use downsample_mode: 'pool' "
                    "for this block, or an odd kernel_size whose derived padding "
                    "preserves the input size before striding.")
        out += identity
        return self.relu(out)


class DepthSeparableConv(nn.Module):
    """Depthwise separable replacement layer (the 'DS3' rows of Table 4)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int, stride: int = 1):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = (stride, stride)
        self.padding = padding

        # the depthwise stage carries no bias: a per-channel constant added here
        # is a linear function of the pointwise stage's input, so the pointwise
        # bias below already spans everything it could express
        self.depthwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=False,
            groups=in_channels
        )
        self.pointwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            padding=0,
            stride=1,
            bias=True
        )

    # deliberately no .weight/.bias: this is two kernels, not one, and there is
    # no single tensor to compare against an analytically merged convolution

    def forward(self, x):
        x = self.depthwise(x)
        return self.pointwise(x)


class BlockWithAMap(nn.Module):
    """Saves the activation map after each forward pass (A in Eq. 3)."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        am = self.block(x)
        self.activation_map = am
        return am


class BlockWithSkip(nn.Module):
    """Wraps a block in an additive skip connection."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return x + self.block(x)
