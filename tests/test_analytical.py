"""The closed-form merge must actually equal applying the two convolutions.

Two regressions live here. The bias double-count: the composed layer used to add
conv2's bias twice, invisible whenever conv2 had no bias (as in a raw ResNet)
and silently wrong the moment BatchNorm was folded into it. And the stride
term: conv1's stride spaces out the positions conv2 reaches, so it multiplies
conv2's dilation in the composed kernel - omitting it produced a
wrong-*sized* output from a function labelled "equivalent".

The stride and dilation support was originally checked in a throwaway script
and never written down, which is why the parameter sweep below is exhaustive
rather than illustrative.
"""
import itertools

import pytest
import torch
from torch import nn

from deep_to_shallow.analytical import (
    align_to_analytical, analytical_distances, calculate_equivalent_convolutional_layer,
    fuse_conv_and_bn, get_analytical_conv, get_analytical_solution,
)
from deep_to_shallow.synthetic import zero_padding_block

TOLERANCE = 1e-5


@pytest.mark.parametrize('conv1_bias', [False, True])
@pytest.mark.parametrize('conv2_bias', [False, True])
@pytest.mark.parametrize('kernel1, kernel2', [(3, 3), (3, 1), (1, 3), (5, 3)])
def test_merged_conv_equals_composition(device, conv1_bias, conv2_bias, kernel1, kernel2):
    """merged(x) == conv2(conv1(x)) for every bias/kernel combination."""
    torch.manual_seed(0)
    conv1 = nn.Conv2d(3, 6, kernel1, padding=kernel1 // 2, bias=conv1_bias)
    conv2 = nn.Conv2d(6, 4, kernel2, padding=0, bias=conv2_bias)

    merged = calculate_equivalent_convolutional_layer(conv1, conv2, device)
    x = torch.randn(2, 3, 12, 12)

    with torch.no_grad():
        assert torch.allclose(merged(x), conv2(conv1(x)), atol=TOLERANCE)


def test_conv2_bias_is_counted_once(device):
    """Adding a constant to conv2's bias shifts the merged bias by the same amount.

    The bug added it twice, so this shift would have been doubled.
    """
    torch.manual_seed(0)
    conv1 = nn.Conv2d(3, 6, 3, padding=1, bias=True)
    conv2 = nn.Conv2d(6, 4, 3, padding=0, bias=True)

    before = calculate_equivalent_convolutional_layer(conv1, conv2, device).bias.clone()
    with torch.no_grad():
        conv2.bias += 1.0
    after = calculate_equivalent_convolutional_layer(conv1, conv2, device).bias

    assert torch.allclose(after - before, torch.ones_like(before), atol=TOLERANCE)


def test_merged_kernel_size_is_the_sum_minus_one(device):
    """The closed form yields a kA + kC - 1 kernel (paper subsection 3.1)."""
    conv1 = nn.Conv2d(3, 6, 3, padding=1, bias=False)
    conv2 = nn.Conv2d(6, 4, 3, padding=0, bias=False)

    merged = calculate_equivalent_convolutional_layer(conv1, conv2, device)

    assert merged.kernel_size == (5, 5)
    assert (merged.in_channels, merged.out_channels) == (3, 4)


@pytest.mark.parametrize('with_second_bn', [False, True])
def test_block_merge_matches_the_block(device, with_second_bn):
    """get_analytical_conv reproduces the block's conv1->bn1->conv2(->bn2) path.

    ``is_with_second_batch=True`` folds bn2 into conv2, which gives conv2 a bias
    - the case the double-count actually corrupted.
    """
    holder = zero_padding_block()
    block = holder.layer1[0]

    merged = get_analytical_conv(holder, 1, 0, device, is_with_second_batch=with_second_bn)

    first = fuse_conv_and_bn(block.conv1, block.bn1, device)
    second = (fuse_conv_and_bn(block.conv2, block.bn2, device) if with_second_bn
              else block.conv2)

    x = torch.randn(2, block.conv1.in_channels, 12, 12)
    with torch.no_grad():
        assert torch.allclose(merged(x), second(first(x)), atol=TOLERANCE)


def test_analytical_weights_are_detached(device):
    """The analytical solution is a fixed reference point, not part of a graph."""
    solution = get_analytical_solution(zero_padding_block(), 1, 0, device)

    assert not solution.weight.requires_grad
    assert not solution.bias.requires_grad
    assert solution.stride == 1


# --- stride and dilation ----------------------------------------------------

STRIDES = (1, 2)
DILATIONS = (1, 2)
KERNELS_1 = (1, 3, 5)
KERNELS_2 = (1, 3)
PADDINGS_1 = (0, 1, 2)


@pytest.mark.parametrize('stride1, stride2', list(itertools.product(STRIDES, STRIDES)))
@pytest.mark.parametrize('dilation1, dilation2', list(itertools.product(DILATIONS, DILATIONS)))
def test_composition_holds_for_every_stride_and_dilation(
        device, stride1, stride2, dilation1, dilation2):
    """merged(x) == conv2(conv1(x)), in value *and* in shape.

    Omitting conv1's stride from the composed kernel gave, for example, a
    (1, 4, 14, 14) 'equivalent' output where the actual composition is
    (1, 4, 6, 6) - a different operator, silently.
    """
    torch.manual_seed(0)
    for kernel1, kernel2, padding1 in itertools.product(KERNELS_1, KERNELS_2, PADDINGS_1):
        conv1 = nn.Conv2d(3, 5, kernel1, stride=stride1, padding=padding1,
                          dilation=dilation1, bias=True)
        conv2 = nn.Conv2d(5, 4, kernel2, stride=stride2, padding=0,
                          dilation=dilation2, bias=True)

        merged = calculate_equivalent_convolutional_layer(conv1, conv2, device)
        x = torch.randn(2, 3, 33, 33)
        with torch.no_grad():
            expected = conv2(conv1(x))
            actual = merged(x)

        where = (f'stride=({stride1},{stride2}) dilation=({dilation1},{dilation2}) '
                 f'kernel=({kernel1},{kernel2}) padding1={padding1}')
        assert actual.shape == expected.shape, f'{where}: {actual.shape} != {expected.shape}'
        assert torch.allclose(actual, expected, atol=2e-5), where


def test_the_composed_stride_is_the_product():
    conv1 = nn.Conv2d(3, 5, 3, stride=2, padding=1, bias=False)
    conv2 = nn.Conv2d(5, 4, 3, stride=3, padding=0, bias=False)

    merged = calculate_equivalent_convolutional_layer(conv1, conv2, torch.device('cpu'))

    assert merged.stride == (6, 6)


def test_conv1_stride_widens_the_composed_kernel():
    """conv1's stride spaces out conv2's taps: K = (k1-1)*d1 + (k2-1)*d2*s1 + 1."""
    conv2 = nn.Conv2d(5, 4, 3, padding=0, bias=False)

    for stride1, expected_k in ((1, 5), (2, 7), (3, 9)):
        conv1 = nn.Conv2d(3, 5, 3, stride=stride1, padding=1, bias=False)
        merged = calculate_equivalent_convolutional_layer(conv1, conv2, torch.device('cpu'))
        assert merged.kernel_size == (expected_k, expected_k), f'stride1={stride1}'


# --- what the closed form is not -------------------------------------------

def test_grouped_convolutions_are_refused(device):
    """A composition of grouped convolutions is not one dense convolution."""
    with pytest.raises(ValueError, match='groups'):
        calculate_equivalent_convolutional_layer(
            nn.Conv2d(4, 4, 3, groups=2), nn.Conv2d(4, 4, 3), device)


def test_a_padded_second_convolution_is_refused(device):
    """The derivation of subsection 3.1 assumes conv2 contributes no padding."""
    with pytest.raises(ValueError, match='padding'):
        calculate_equivalent_convolutional_layer(
            nn.Conv2d(3, 4, 3), nn.Conv2d(4, 4, 3, padding=1), device)


def test_non_square_parameters_are_refused(device):
    with pytest.raises(ValueError, match='square'):
        calculate_equivalent_convolutional_layer(
            nn.Conv2d(3, 4, (3, 5)), nn.Conv2d(4, 4, 3), device)


# --- comparing the learned layer against the closed form --------------------

class _Block:
    """The parts of MergedBlock that analytical_distances reads."""

    def __init__(self, label, layer, analytical):
        self.label, self.layer, self.analytical = label, layer, analytical


def _solution(weight, bias, stride):
    from deep_to_shallow.shrink.base import AnalyticalSolution
    return AnalyticalSolution(weight=weight, bias=bias, stride=stride)


def test_a_smaller_learned_kernel_is_centre_embedded():
    learned = torch.ones(4, 3, 3, 3)
    analytical = torch.zeros(4, 3, 5, 5)

    aligned = align_to_analytical(learned, analytical)

    assert aligned.shape == analytical.shape
    assert (aligned[:, :, 1:4, 1:4] == 1).all()
    assert aligned[:, :, 0, :].sum() == 0        # the outer ring stays zero


def test_distances_are_reported_when_the_operators_match():
    layer = nn.Conv2d(3, 4, 3, padding=1)
    block = _Block('l2-b1', layer, _solution(torch.zeros(4, 3, 5, 5), torch.zeros(4), stride=1))

    distances = analytical_distances([block])

    assert 'mean-L1-analytical-ws-l2-b1' in distances
    assert 'mean-L1-analytical-bias-l2-b1' in distances


def test_a_stride_mismatch_is_skipped_not_reported():
    """A stride-2 closed form and a stride-1 learned layer are different operators.

    The learned layer always runs at stride 1 inside BlockWithRes and the spatial
    reduction happens afterwards, so their kernels are not comparable. Reporting
    a number here would look exactly like the meaningful case.
    """
    layer = nn.Conv2d(64, 128, 3, padding=1)          # stride 1
    block = _Block('l2-b0',
                   layer,
                   _solution(torch.zeros(128, 64, 7, 7), torch.zeros(128), stride=2))

    distances = analytical_distances([block])

    assert 'mean-L1-analytical-ws-l2-b0' not in distances
    assert distances['analytical-skipped-l2-b0'] == 'stride 2 vs 1'


def test_a_replacement_without_a_single_kernel_is_skipped():
    from deep_to_shallow.modules import DepthSeparableConv

    block = _Block('b4-c0',
                   DepthSeparableConv(8, 8, 3, 1),
                   _solution(torch.zeros(8, 8, 5, 5), torch.zeros(8), stride=1))

    assert analytical_distances([block]) == {}


# --- folding BatchNorm ------------------------------------------------------

@pytest.mark.parametrize('conv_kwargs', [
    dict(),
    dict(stride=2),
    dict(dilation=2, padding=2),
    dict(groups=4),
    dict(dilation=3, padding=3, groups=4),
])
def test_fusing_bn_preserves_the_function(device, conv_kwargs):
    """Folding BatchNorm rescales output channels; it changes nothing else.

    stride, padding, dilation and groups used to be dropped when the fused
    convolution was rebuilt - silently for dilation, loudly for groups.
    """
    torch.manual_seed(0)
    conv = nn.Conv2d(4, 4, 3, bias=False, **conv_kwargs)
    bn = nn.BatchNorm2d(4).eval()
    nn.init.normal_(bn.weight)
    nn.init.normal_(bn.bias)

    fused = fuse_conv_and_bn(conv, bn, device)
    x = torch.randn(2, 4, 16, 16)

    with torch.no_grad():
        assert torch.allclose(fused(x), bn(conv(x)), atol=TOLERANCE)
