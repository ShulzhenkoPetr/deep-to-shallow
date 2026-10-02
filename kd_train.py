"""The paper's method, end to end (Algorithm 1).

``run`` is the whole thing and takes the logger as an argument; ``main`` is the
hydra entrypoint that opens a wandb run and hands it over. Splitting them is
what makes this script testable: the logger is the only part that needs a
network and an account, and a no-op ``None`` is already handled everywhere it
is used.
"""
from typing import Dict, Optional

import torch
from torch import nn
import wandb
import hydra

# importing deep_to_shallow re-registers the architecture packages under the
# top-level names that pickled checkpoints record, so torch.load can resolve them
# (see deep_to_shallow/checkpoint_compat.py)
from deep_to_shallow.datasets import get_test_dataloader
from deep_to_shallow.shrink import build_shrunk_model
from deep_to_shallow.loop import train_shrunk_model
from deep_to_shallow.evaluate import compare_reference_and_shrunk

CONFIG_DIR = "./configs/hydra/"
DEFAULT_CONFIG = "cifar_resnet"


def run(config: Dict, logger=None, device: Optional[torch.device] = None) -> nn.Module:
    """Builds the Shrunk model, scores it against the Reference, trains, scores again."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    setup = build_shrunk_model(config, device)

    trainable = {name for name, param in setup.shrunk.named_parameters() if param.requires_grad}
    print(f'Merged layers: {[block.label for block in setup.merged_blocks]}')
    print(f'Trainable tensors: {len(trainable)} of '
          f'{sum(1 for _ in setup.shrunk.parameters())}')

    # built once and reused: the before/after comparisons score the same set
    test_dataloader = get_test_dataloader(config)

    compare_reference_and_shrunk(setup.reference, setup.shrunk, config, device, logger,
                                 test_dataloader=test_dataloader)

    trained_shrunk = train_shrunk_model(setup, config, device, logger)

    compare_reference_and_shrunk(setup.reference, trained_shrunk, config, device, logger,
                                 test_dataloader=test_dataloader)

    return trained_shrunk


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name=DEFAULT_CONFIG)
def main(config: Dict) -> None:
    print(config.exp_name)

    logger = wandb.init(
        project=config.project_name,
        name=config.exp_name
    )
    try:
        run(config, logger)
    finally:
        logger.finish()


if __name__ == '__main__':
    main()
