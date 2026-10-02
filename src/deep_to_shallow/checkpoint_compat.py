"""Keeps pickled checkpoints loadable after the architecture modules moved.

Checkpoints are saved with ``torch.save(model)``, so the pickle records the
fully qualified import path of every class it contains - literally the strings
``models.model_modules`` and ``cifar10_models.*``, from back when those
packages sat at the repository root. ``torch.load`` re-imports those exact
names, so they have to resolve even though the code now lives under
``deep_to_shallow``.

register_checkpoint_modules() aliases the old top-level names onto the
relocated packages. Aliasing the package is enough: Python resolves
``models.model_modules`` through the parent's ``__path__``, so submodules do
not need registering individually.

This only exists for checkpoints produced elsewhere (e.g. by EASIER). Anything
this repo saves is a plain state_dict, which needs none of it.
"""
import sys

# old top-level name -> module under this package
RELOCATED_PACKAGES = {
    'models': 'deep_to_shallow.models',
    'cifar10_models': 'deep_to_shallow.cifar10_models',
}


def register_checkpoint_modules() -> None:
    """Makes the relocated architecture packages importable under their old names.

    A name already present in sys.modules, or importable in its own right, is
    left alone - so a project of your own that happens to have a ``models``
    package is never shadowed by this one.
    """
    import importlib
    import importlib.util

    for legacy_name, actual_name in RELOCATED_PACKAGES.items():
        if legacy_name in sys.modules:
            continue
        try:
            if importlib.util.find_spec(legacy_name) is not None:
                continue                      # a real package of that name exists
        except (ImportError, ValueError):
            pass                              # not importable, so the alias is safe

        sys.modules[legacy_name] = importlib.import_module(actual_name)
