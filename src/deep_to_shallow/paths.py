"""Repository path helpers.

Gives configs and scripts a single source of truth for the repository root,
so paths for data/checkpoints/outputs can be written relative to the repo
instead of hardcoding machine-specific absolute paths.
"""
from pathlib import Path

from omegaconf import OmegaConf


def get_repo_root() -> Path:
    """Returns the repository root directory (the parent of src/)."""
    return Path(__file__).resolve().parents[2]


def _join(value, separator: str = '-') -> str:
    """Renders a config value into something usable in a path or a run name.

    ``layer_nbr`` may be a scalar or a list, and ``exp_name`` becomes a
    directory. Interpolating a list directly gives ``l[2, 3]`` - brackets and a
    space in a path - so lists are joined instead: ``l2-3``.
    """
    if isinstance(value, (list, tuple)) or hasattr(value, '__iter__') and not isinstance(value, str):
        return separator.join(str(item) for item in value)
    return str(value)


def register_omegaconf_resolvers() -> None:
    """Registers the resolvers used throughout configs/*.yaml.

    Examples, in a yaml config:
        data: '${repo_root:}/data/CIFAR10'
        exp_name: 'l${join:${layer_nbr}}'      # 'l2' or 'l2-3'
    """
    OmegaConf.register_new_resolver("repo_root", lambda: str(get_repo_root()), replace=True)
    OmegaConf.register_new_resolver("join", _join, replace=True)
