"""CIFAR-10 architecture definitions referenced by pickled checkpoints.

Every module in this package is vendored verbatim from
https://github.com/huyvnphan/PyTorch_CIFAR10 (MIT, Copyright (c) 2021 Huy Phan).
See the NOTICE file at the repository root for the full license text. They are
the CIFAR-10 variants of the standard architectures - a 3x3 stem instead of
7x7, no initial max-pool - which is why they are vendored rather than imported
from torchvision.

Importable as ``cifar10_models`` as well, via deep_to_shallow.checkpoint_compat.

Most of these modules are imported by nothing in this package, and that is not
dead code: ``torch.save(model)`` records a class's import path, so every
architecture a Reference checkpoint might contain has to remain resolvable for
``torch.load`` to work. Deleting one breaks loading checkpoints that use it.
"""
