"""Types and preconditions shared by the per-architecture shrink builders."""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from torch import nn

from deep_to_shallow.modules import BlockWithAMap
# re-exported: the builders have always imported these from here, and
# analytical.py needs them too without importing this package (which would be
# circular - shrink/__init__ imports the builders, which import analytical)
from deep_to_shallow.linearization import (       # noqa: F401
    LIVE_ACTIVATIONS, check_linearized, is_live_activation,
)


@dataclass
class AnalyticalSolution:
    """The closed-form merge of one block, for the Table 1 comparison.

    Carries the ``stride`` as well as the weights. Two convolutions of different
    stride are different operators, so a distance between their kernels is not a
    distance between the functions they compute - and the closed form produces a
    strided convolution whenever conv1 was strided, while the learned
    replacement always runs at stride 1 inside BlockWithRes.
    """

    weight: torch.Tensor
    bias: torch.Tensor
    stride: int = 1

    def __iter__(self):
        """Unpacks as ``(weight, bias)``, as this used to be a plain tuple."""
        return iter((self.weight, self.bias))


@dataclass
class MergedBlock:
    """One replacement layer created in the Shrunk model.

    ``label`` identifies it in log keys; ``layer`` is the trainable replacement
    itself - a Conv2d, a DepthSeparableConv, or (for Swin) a Linear, which is
    why it is not called ``conv``; ``analytical`` holds the closed-form solution
    for this block when one exists.
    """

    label: str
    layer: nn.Module
    analytical: Optional[AnalyticalSolution] = None


@dataclass
class ShrunkSetup:
    """Everything the training loop needs, with no rediscovery from config."""

    reference: nn.Module
    shrunk: nn.Module
    merged_blocks: List[MergedBlock] = field(default_factory=list)
    # (reference probe, shrunk probe) at corresponding positions, for Eq. 3
    amap_pairs: List[Tuple[BlockWithAMap, BlockWithAMap]] = field(default_factory=list)

    @property
    def has_analytical(self) -> bool:
        return any(b.analytical is not None for b in self.merged_blocks)

    def reference_amaps(self) -> List[torch.Tensor]:
        return [ref.activation_map for ref, _ in self.amap_pairs]

    def shrunk_amaps(self) -> List[torch.Tensor]:
        return [shrunk.activation_map for _, shrunk in self.amap_pairs]

    def trainable_parameters(self) -> List[nn.Parameter]:
        """The parameters the optimizer should see - only the merged layers.

        Everything else in the Shrunk model is frozen, so handing the optimizer
        ``shrunk.parameters()`` makes it iterate ~20x more tensors than needed
        every step, and removes the safety margin: anything that later unfreezes
        a layer would start training it with no visible change to this code.
        """
        return [p for p in self.shrunk.parameters() if p.requires_grad]

    def check_only_merged_layers_train(self) -> None:
        """Asserts the paper's 'only the merged layers are optimized' claim.

        Raises rather than warns: a stray trainable tensor means the run is not
        the experiment the paper describes. Which is why it is *not* called
        under ``freeze: none`` - Figure 3's "Full train (CE)" baseline is
        deliberately not that experiment, and this assertion firing on it is
        what made that curve unreachable from any config.
        """
        merged_ids = {id(p) for block in self.merged_blocks
                      for p in block.layer.parameters()}
        stray = [name for name, param in self.shrunk.named_parameters()
                 if param.requires_grad and id(param) not in merged_ids]
        if stray:
            raise ValueError(
                f"{len(stray)} parameter(s) outside the merged layers are trainable: "
                f"{stray[:5]}{' ...' if len(stray) > 5 else ''}. Only the merged "
                "replacement layers should be optimized (Algorithm 1).")

        missing = [block.label for block in self.merged_blocks
                   if not any(p.requires_grad for p in block.layer.parameters())]
        if missing:
            raise ValueError(
                f"merged layer(s) {missing} have no trainable parameters, so nothing "
                "would be optimized for them")


def merged_padding(kernel_size: int) -> int:
    """The padding that keeps the merged layer's output the size of its input.

    Used to be a separate ``student_padding`` config key, which had to satisfy
    ``padding == (kernel_size - 1) / 2`` and was never checked - the shipped
    optuna config in fact set kernel_size 3 with padding 2, which grows the
    feature map and breaks the residual add. Deriving it removes the class of
    error entirely.
    """
    if kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be odd to preserve spatial dimensions, got {kernel_size}")
    return (kernel_size - 1) // 2


FREEZE_MODES = ('merged', 'none')


def freeze_mode(config) -> str:
    """Which of the Shrunk model's layers the optimizer is allowed to move.

    ``merged`` is the paper's method (Algorithm 1 line 2): everything outside
    the replacement layers stays frozen, and ``check_only_merged_layers_train``
    asserts it. ``none`` unfreezes the rest of the Shrunk model, which is what
    Figure 3's "Full train (CE)" and standard-KD baselines need - the same
    Shrunk architecture, trained the ordinary way, so that what Figure 3
    compares is the training strategy and not the architecture.

    The Reference is frozen under both: it is the supervision signal.

    Defaulted rather than required, and the default is the method.
    """
    mode = getattr(config, 'freeze', 'merged')
    if mode not in FREEZE_MODES:
        raise ValueError(
            f"unknown freeze mode {mode!r}; expected one of {list(FREEZE_MODES)} "
            "('merged' trains only the replacement layers, as the paper's method does; "
            "'none' trains the whole Shrunk model, for the Figure 3 baselines)")
    return mode


DOWNSAMPLE_MODES = ('pool', 'stride')


def downsample_mode(config) -> str:
    """How a merged block reaches the residual path's resolution.

    ``pool`` (the default, and what every published number was produced with)
    runs the merged convolution at stride 1 and reduces afterwards with an
    adaptive average pool. ``stride`` folds the block's own stride into the
    convolution, which costs roughly a quarter of the multiply-accumulates but
    is a different operator, so the two are not interchangeable.

    Defaulted rather than required: a config written before this key existed
    means ``pool``, which is what it ran.
    """
    mode = getattr(config, 'downsample_mode', 'pool')
    if mode not in DOWNSAMPLE_MODES:
        raise ValueError(
            f"unknown downsample_mode {mode!r}; expected one of {list(DOWNSAMPLE_MODES)}")
    return mode


def block_stride(block, conv_names) -> int:
    """The total spatial reduction of the convolutions being merged.

    A merged layer replacing them has to reproduce it in one step, so the
    strides compose: a BasicBlock strides in conv1, a Bottleneck in conv2, and
    reading the product means the builder never has to know which.
    """
    stride = 1
    for name in conv_names:
        conv_stride = getattr(block, name).stride
        first, second = conv_stride
        if first != second:
            raise ValueError(
                f"{name} has stride {tuple(conv_stride)}; a single merged layer is built "
                "with one stride for both spatial dimensions")
        stride *= int(first)
    return stride


def as_list(value) -> List:
    """Normalises a config field that may be given as a scalar or a sequence."""
    if isinstance(value, (list, tuple)):
        return list(value)
    try:                                    # omegaconf ListConfig and friends
        from omegaconf import ListConfig
        if isinstance(value, ListConfig):
            return list(value)
    except ImportError:
        pass
    return [value]
