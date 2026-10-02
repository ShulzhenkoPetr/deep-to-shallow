# From Deep to Shallow: Unconstrained and Efficient Layer Merging Strategy

Code release for the paper *"From Deep to Shallow: Unconstrained and Efficient Layer Merging Strategy"*
(Shulzhenko, Spadaro, Tartaglione). Given a model whose redundant activations have already been
linearized (e.g. by [EASIER](https://github.com/EIDOSLAB/EASIER)), this repo learns a compact
replacement layer for each linearized block, using a loss that combines classification,
distillation, and activation-alignment terms (Algorithm 1 / Eq. 4 in the paper) - working under
padding, stride, dilation, and kernel-size configurations where an analytical merging solution
doesn't exist.

## Layout

- `src/deep_to_shallow/` - the method itself:
  - `shrink/` - Algorithm 1 lines 1-2: replaces each linearized block with a single trainable
    layer. One module per architecture (`resnet.py`, `vgg.py`, `mobilenet.py`, `swin.py`) behind a
    `model_name` lookup. Returns a `ShrunkSetup` holding the Reference model, the Shrunk model, the
    merged layers, and the paired activation-map probes used by Eq. 3.
  - `loop.py` - Algorithm 1 lines 3-8: the fine-tuning loop and checkpointing.
  - `evaluate.py` - per-epoch metrics, and the Reference-vs-Shrunk test comparison.
  - `factories.py` - builds the criterion, optimizer and LR schedules from the config.
  - `losses.py` - the three loss terms of Eq. 4; `modules.py` - the replacement-layer blocks.
  - `analytical.py` - closed-form merging (subsection 3.1), the Table 1 baseline.
  - `utils.py` - metric meters, seeding, checkpointing; `datasets/` - dataloaders for CIFAR-10,
    PACS, Tiny-ImageNet, VLCS and ImageNet-1k behind one `get_dataloaders(config)`, plus a
    `FAKE` generated-noise set used by the smoke config and the tests.
  - `synthetic.py` - untrained Reference models with the right activations already linearized.
    They stand in for a real checkpoint so the repo can be smoke-tested and unit-tested; they
    are never a source of results.
  - `models/`, `cifar10_models/` - architecture definitions. Checkpoints saved with
    `torch.save(model)` record the class import paths `models.*` and `cifar10_models.*` from when
    these sat at the repository root, so `checkpoint_compat.py` re-registers them under those
    top-level names on `import deep_to_shallow`. That happens automatically and is skipped if a
    package of the same name already exists in your environment.
- `kd_train.py`, `optuna_optimize.py`, `simple_finetune.py` - the three entrypoint scripts, at the
  repo root. `kd_train.py` is the main one and implements the paper's method; its `run(config,
  logger)` is the whole pipeline with the logger injected, and `main` is the hydra wrapper that
  opens a wandb run. The other two are a hyperparameter-search helper and a plain fine-tuning
  baseline, respectively; both read a YAML config like everything else.
- `configs/hydra/` - one config per architecture/dataset combination (`cifar_resnet`,
  `cifar_vgg`, `cifar_mobilenet`, `imagenet_resnet`, `imagenet_resnet50`, `imagenet_swin`,
  `pacs_resnet`, `tinet_resnet`, `vlcs_resnet`), the three Figure 3 baselines (`fig3_*`), and
  `smoke.yaml`; `configs/optuna/` - the search space used to pick the loss weights;
  `configs/finetune/` - the plain fine-tuning baseline's settings.
- `scripts/` - `make_smoke_checkpoint.py` writes the stand-in Reference the smoke config needs.
- `tests/` - the test suite (`pytest`).

## Installation

The project is set up for [uv](https://docs.astral.sh/uv/), which is the path that is
tested; every command below is written as `uv run ...`. Plain pip works too — see the bottom
of this section.

```bash
uv sync
```

This creates a `.venv` with all dependencies (PyTorch, Hydra, Optuna, wandb, ...) pinned in
`uv.lock`.

**CPU-only install.** `uv.lock` resolves PyTorch to a CUDA build: several gigabytes, most of
it CUDA runtime you do not need without an NVIDIA GPU. On a laptop, or in CI, install the CPU
wheels instead:

```bash
uv venv
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e '.[dev]' --no-deps      # or: uv pip install -e .
```

Tested with Python 3.10–3.12 and PyTorch 2.x. The tests and the smoke config run on CPU;
nothing in the package requires a GPU.

With pip instead of uv:

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

## Verify the install

Neither a dataset nor a checkpoint is needed to check that everything works:

```bash
uv run python scripts/make_smoke_checkpoint.py    # a stand-in linearized ResNet-18
uv run python kd_train.py --config-name smoke     # ~1 minute on CPU
```

The smoke config trains two epochs over generated noise against an untrained Reference. Every
number it prints is meaningless; the point is that the run completes. Set `WANDB_MODE=offline`
to skip the wandb login.

The test suite runs on the same synthetic models and needs nothing else either:

```bash
uv run --group dev pytest
```

## Expected data/checkpoint layout

Configs reference paths relative to the repo root via a `${repo_root:}` placeholder, so a fresh
clone works out of the box once you populate:

- `data/` - datasets, one subfolder per dataset (`data/ImageNet`, `data/VLCS`,
  `data/tiny-imagenet-200`, ...; CIFAR-10 downloads itself into `data/` automatically).
- `checkpoints/` - your linearized Reference model checkpoints (e.g. from EASIER), one per config's
  `checkpoint_path`. These aren't produced by this repo - the config `checkpoint_path` values are
  placeholders you need to point at your own checkpoint files.

> **A note on `checkpoint_path`.** A Reference checkpoint is a whole model saved with
> `torch.save(model)`, so loading it needs `torch.load(..., weights_only=False)` — which
> unpickles, and unpickling runs whatever the file says to run. Point `checkpoint_path` only at
> checkpoints you produced or otherwise trust; a checkpoint downloaded from somewhere is
> executable code, not data. (The Shrunk model is a `deepcopy` of the Reference rather than a
> second `torch.load` of the same file, so a run unpickles it once.)

## Quick start

```bash
uv sync
uv run python kd_train.py                              # trains configs/hydra/cifar_resnet.yaml
uv run python kd_train.py --config-name imagenet_resnet # or pick another config
uv run python kd_train.py lr=0.05 num_epochs=50         # override any field from the CLI
```

Training logs to Weights & Biases; run `wandb login` first, or set `WANDB_MODE=offline` to skip that.

## Writing a config

A config names the Reference checkpoint, which blocks to merge, the objective, and the schedule.
Everything else about the merge is read off the Reference model rather than restated, so a config
cannot contradict the checkpoint it points at:

| Derived from the Reference | Instead of a config key |
|---|---|
| Whether the merged block keeps a trailing ReLU | `add_relu` |
| Whether a closed-form solution exists (conv2 uses zero padding) | `is_with_padding` |
| Which Reference activations pair with the merged blocks in Eq. 3 | `teacher_am_i` |
| The padding that preserves spatial dimensions, `(kernel_size - 1) / 2` | `student_padding` |

Which block to merge is named per architecture:

| `model_name` | Key | Meaning | Replacement layer |
|---|---|---|---|
| `ResNet` | `layer_nbr` / `block_nbr` | the BasicBlock or Bottleneck at `layerN[i]` | a `kernel_size` conv, or a depthwise separable one |
| `VGG` | `identity_i` | position of the linearized activation in `features` | a `kernel_size` conv |
| `MobileNetv2` | `identity_i` | `[block, conv]` pairs inside `features` | always a depthwise separable 3×3 |
| `SwinT` | `layer_i` / `block_i` | the transformer block whose MLP collapses | a single `Linear` |

Note that `identity_i` means different things for VGG (a flat position) and MobileNetv2 (a pair) —
they index different structures. `layer_nbr`/`block_nbr` and VGG's `identity_i` accept a list to
merge several blocks in one run. `kernel_size` applies only where there is a kernel to choose, so
the MobileNetv2 and Swin configs do not set it.

`is_with_AMap_loss` (the activation-alignment term of Eq. 3) works for ResNet, VGG and
MobileNetv2. It is off in the MobileNetv2 config rather than unsupported: the merge there replaces
expand → depthwise → project with a single depthwise separable convolution, so it constrains the
block harder than a ResNet merge does and `am_loss_w` is worth tuning before use. Swin refuses the
key — its "activation map" is a sequence of tokens, and what Eq. 3 means for one is an open
question rather than an implementation detail.

For VGG, `init` chooses how the merged convolution starts out:

| `init` | Meaning |
|---|---|
| `none` | random initialisation |
| `mean` | the mean of the two convolutions it replaces; needs their kernels to be the same shape |
| `mean_over_inputs` | the same, with the second kernel first collapsed over its input channels — the form that works where the channel counts differ |

Asking for a mode that cannot be honoured is an error naming the channel counts, not a silent
fallback to random weights.

Both ResNet block shapes are supported, and which one is in front is read off the Reference:

| Reference block | Merge target | Activations that must be linearized |
|---|---|---|
| `BasicBlock` (ResNet-18/34) | `conv1.in_channels → conv2.out_channels` | `relu1` |
| `Bottleneck` (ResNet-50, Table 2) | `conv1.in_channels → conv3.out_channels` | both internal ones |

A `Bottleneck` applies one shared `relu` module at three positions — after `bn1`, after `bn2`,
and after the residual add — so a Reference linearized on that block has lost all three at once,
and the replacement has no trailing ReLU either, faithfully. One replacement convolution spans
both internal activations, so a block with either one still live is refused rather than partly
merged. Note that `kernel_size` matters more here than for a BasicBlock: a Bottleneck is cheap
*because* it is narrow in the middle, and a 3×3 kernel across its full width is several times
the block it replaces — the build warns when the replacement comes out larger. See
`configs/hydra/imagenet_resnet50.yaml`.

### Keys that select a strategy rather than a shape

| Key | Values | Meaning |
|---|---|---|
| `freeze` | `merged` (default), `none` | `merged` is the paper's method: only the replacement layers are optimized, asserted at build time. `none` trains the whole Shrunk model — Figure 3's baselines. The Reference is frozen under both. |
| `downsample_mode` | `pool` (default), `stride` | How a merged block that downsamples reaches the residual's resolution. `pool` runs the merged conv at stride 1 and reduces afterwards, which is what every published number was produced with; `stride` folds the reduction into the convolution (~4× fewer multiply-accumulates, and a different operator). ResNet only. |
| `amap_distance` | `L1` (default), `L2` | The distance in Eq. 3. `L1` is the elementwise mean the published runs used and `w_A = 0.14` was tuned against; `L2` is the squared L2 norm Eq. 3 is written with. They are not interchangeable — a weight tuned for one does not transfer. |

The loss weights carry the paper's own names, so a config reads against Eq. 4 directly:
`w_CE * L_CE + w_D * L_D + w_A * L_A`, with `w_D = 1.97`, `w_A = 0.14`, `w_CE = 0.225`
(subsection 4.1), and `w_CE = 0.5` for a low-accuracy Reference — which is why
`tinet_resnet.yaml` uses it. A weight of `0` is an ablation; there is no fourth weight.

Figure 3's four training strategies are four configs: `fig3_full_train_ce`, `fig3_kd`,
`fig3_kd_amap`, and `cifar_resnet` ("Ours"). They share an architecture and a Reference and
differ only in `freeze` and `criterion_name`, which is what the figure compares.

`seed` fixes the data order, the train/val split and the initialisation of the merged layers.
It does not make a GPU run bit-reproducible - cuDNN picks non-deterministic kernels unless
`deterministic: True`, which asks for reproducible ones at a real throughput cost.

The learning rate warms up linearly over `nbr_warmup_batches` optimizer steps and is then handed
to `scheduler_name` (`StepLR` or `OneCycleLR`). Exactly one of the two owns the rate at any moment
— see `factories.LinearWarmup` for why that matters.

## Checkpoints produced

Each run writes to `${saving_path}/${dataset_name}/${exp_name}/`:

- `checkpoint_epoch_<n>.pth` - the `k_ckpts` best epochs by `monitor_metric` (`ckpt_mode` picks
  max or min), written as they are found so an interrupted run still leaves usable weights.
- `checkpoint_last_epoch_<n>.pth` - the final epoch, which is what the paper's tables report.
- `config.yaml` - the fully resolved config that produced them.

Each `.pth` is a plain `state_dict` for the whole Shrunk model, so evaluating one only needs the
same architecture:

```python
from omegaconf import OmegaConf
import torch
from deep_to_shallow.shrink import build_shrunk_model

config = OmegaConf.load('checkpoints/end2end/CIFAR/<exp_name>/config.yaml')
setup = build_shrunk_model(config)               # rebuilds the Shrunk architecture
setup.shrunk.load_state_dict(torch.load('.../checkpoint_last_epoch_199.pth'))
```

## Linting

```bash
uv run --group dev ruff check .
```

The rule selection lives in `pyproject.toml` (`F`, `E9`, `B`, `ARG`, `SIM`). The vendored
architecture packages are excluded — reformatting them would make the diff against upstream
unreadable, which is the point of keeping them verbatim.

## License

MIT - see [LICENSE](LICENSE).

### Third-party code

Parts of this repository are vendored from other projects and remain under their own licenses.
See [NOTICE](NOTICE) for the full texts:

- `src/deep_to_shallow/cifar10_models/` — [huyvnphan/PyTorch_CIFAR10](https://github.com/huyvnphan/PyTorch_CIFAR10), MIT.
- `src/deep_to_shallow/models/` — derived from [torchvision](https://github.com/pytorch/vision), BSD-3-Clause.
  `BasicBlock`'s shared `relu` is split into `relu1`/`relu2` there, which is the modification the
  whole method operates on.
- `analytical.fuse_conv_and_bn` — from [nenadmarkus.com](https://nenadmarkus.com/p/fusing-batchnorm-and-conv/).
