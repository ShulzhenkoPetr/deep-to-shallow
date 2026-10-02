"""Writes an untrained, linearized Reference checkpoint for the smoke config.

Every experiment config points at a checkpoint produced elsewhere (EASIER or a
similar layer-collapse method), so a fresh clone cannot be run at all. This
produces a stand-in of the right shape - a ResNet-18 with layer2[1].relu1
replaced by nn.Identity - so that

    uv run python scripts/make_smoke_checkpoint.py
    uv run python kd_train.py --config-name smoke

exercises the whole pipeline in about a minute, with no data and no network.

The weights are random. The resulting accuracies mean nothing; only the fact
that the run completes does.
"""
import argparse
from pathlib import Path

import torch

from deep_to_shallow.paths import get_repo_root
from deep_to_shallow.synthetic import linearized_resnet

DEFAULT_PATH = get_repo_root() / 'checkpoints' / 'smoke_resnet18_linearized'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o', '--output', type=str, default=str(DEFAULT_PATH),
                        help='where to write the checkpoint')
    parser.add_argument('--layer-nbr', type=int, default=2)
    parser.add_argument('--block-nbr', type=int, default=1)
    parser.add_argument('--num-classes', type=int, default=10)
    args = parser.parse_args()

    model = linearized_resnet(blocks=((args.layer_nbr, args.block_nbr),),
                              num_classes=args.num_classes)

    output = Path(args.output)
    if not output.is_absolute():
        output = get_repo_root() / output
    output.parent.mkdir(parents=True, exist_ok=True)

    # torch.save(model), not a state_dict: that is the format the Reference
    # checkpoints this repo consumes are in (see checkpoint_compat.py)
    torch.save(model, output)
    print(f'Wrote a linearized ResNet-18 (layer{args.layer_nbr}[{args.block_nbr}].relu1 '
          f'= Identity) to:\n  {output}')


if __name__ == '__main__':
    main()
