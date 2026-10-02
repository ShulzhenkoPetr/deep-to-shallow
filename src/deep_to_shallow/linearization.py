"""The precondition the whole method rests on: was the activation linearized?

Merging two linear operations is only valid once the activation between them
has become an identity (paper subsection 3.2). Both merge paths need to ask
that question - the loss-based one in ``shrink/`` and the closed-form one in
``analytical.py`` - so it lives here, below both, rather than in either.

They disagreed once: ``analytical`` demanded exactly ``nn.Identity`` while
``shrink`` accepted anything it could not prove was non-linear. A Reference
linearized by a method that leaves its own module behind passed one and failed
the other, with an error message contradicting the check that had just passed
it. One predicate, one answer.
"""
from torch import nn

# We can't require a linearized activation to be exactly nn.Identity - the
# linearization method upstream (EASIER, TLC, ...) may leave its own module
# behind - so instead refuse the cases we can prove are still non-linear.
LIVE_ACTIVATIONS = (
    nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.RReLU, nn.GELU, nn.SiLU,
    nn.ELU, nn.CELU, nn.SELU, nn.Hardswish, nn.Hardsigmoid, nn.Hardtanh,
    nn.Mish, nn.Sigmoid, nn.Tanh, nn.Softplus,
)


def is_live_activation(module) -> bool:
    """True if this module is definitely still a non-linearity."""
    return isinstance(module, LIVE_ACTIVATIONS)


def check_linearized(activation, where: str) -> None:
    """Refuses to merge across an activation that was never linearized.

    Merging across a live one produces weights that approximate nothing in
    particular.
    """
    if is_live_activation(activation):
        raise ValueError(
            f"{where} is still {type(activation).__name__}, not a linearized (identity) "
            "activation - this block cannot be merged. Point the config at a block whose "
            "activation was linearized, or run a layer-collapse method (e.g. EASIER) first.")
