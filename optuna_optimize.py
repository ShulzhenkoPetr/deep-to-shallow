"""Hyperparameter search over the loss weights of Eq. 4.

The schedule is deliberately fixed while the weights are tuned - the search
space is ``w_D``, ``w_CE``, ``w_A``, the temperature and the learning rate - and
everything else is built by the same factories the main loop uses, so the two
cannot drift apart.

It used to call ``get_cifar10`` directly, which meant ``dataset_name`` was read
by the config test and ignored by the run; and it rebuilt ``StepLR`` and
``Schedulers`` by hand, which is the kind of duplicate that stays correct right
up until ``build_schedulers`` changes.
"""
import argparse
from functools import partial
from tqdm import tqdm
from types import SimpleNamespace

import torch
import optuna

from deep_to_shallow.paths import get_repo_root
from deep_to_shallow.datasets import get_dataloaders
from deep_to_shallow.shrink import build_shrunk_model
from deep_to_shallow.loop import train_epoch
from deep_to_shallow.evaluate import validate_shrunk
from deep_to_shallow.factories import (
    build_criterion, build_optimizer, build_schedulers, decay_parameter_groups,
)
from deep_to_shallow.losses import AMapTempLoss
from deep_to_shallow.utils import load_config, set_seed, mean_of_top_k

# the schedule the search holds fixed. Named here rather than written into the
# StepLR call, because the point is that they are constants of the search.
SEARCH_SCHEDULER = 'StepLR'
SEARCH_SCH_STEP = 100
SEARCH_SCH_GAMMA = 0.1
SEARCH_WEIGHT_DECAY = 1e-4


def _search_config(config, trial):
    """The config the trial runs under: the base one plus the sampled values.

    Returned as a copy so the base config is not mutated across trials, and so
    that ``build_optimizer``/``build_schedulers`` see exactly the keys they
    would see in a real run.
    """
    sampled = SimpleNamespace(
        T=trial.suggest_categorical('T', [2, 5, 7, 10]),
        w_D=trial.suggest_float('w_D', 1.0, 2.0),
        w_CE=trial.suggest_float('w_CE', 0.1, 2.0),
        w_A=trial.suggest_float('w_A', 0, 0.5),
        amap_distance=getattr(config, 'amap_distance', 'L1'),
        lr=trial.suggest_float('learning_rate', 1e-2, 1e-1, log=True),
        weight_decay=SEARCH_WEIGHT_DECAY,
        scheduler_name=SEARCH_SCHEDULER,
        sch_step=SEARCH_SCH_STEP,
        sch_gamma=SEARCH_SCH_GAMMA,
        momentum=0.9,
    )
    if config.optimizer_name == 'Adam':
        # Adam's betas are part of the search; build_optimizer fixes them, so
        # this branch builds its own optimizer below
        sampled.adam_beta_0 = trial.suggest_float('adam_beta_0', 0.5, 0.9999)
        sampled.adam_beta_1 = trial.suggest_float('adam_beta_1', 0.5, 0.9999)
        sampled.is_amsgrad = trial.suggest_categorical('is_amsgrad', [True, False])

    merged = SimpleNamespace(**{**dict(config), **vars(sampled)})
    return merged


def _optimizer(trial_config, trainable_params):
    if trial_config.optimizer_name != 'Adam':
        return build_optimizer(trial_config, trainable_params)

    return torch.optim.Adam(
        params=decay_parameter_groups(trainable_params, float(trial_config.weight_decay)),
        lr=float(trial_config.lr),
        betas=(trial_config.adam_beta_0, trial_config.adam_beta_1),
        eps=1e-5,
        amsgrad=trial_config.is_amsgrad,
    )


def objective(trial, config):
    set_seed(config.seed, deterministic=getattr(config, 'deterministic', False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trial_config = _search_config(config, trial)

    setup = build_shrunk_model(trial_config, device)
    loaders = get_dataloaders(trial_config, size_train_set=0.9, transform_train=True)

    criterion = build_criterion(trial_config, loss_fn=AMapTempLoss(trial_config))

    # only the merged layers are optimized, same as the main training loop
    setup.check_only_merged_layers_train()
    trainable_params = setup.trainable_parameters()
    optimizer = _optimizer(trial_config, trainable_params)
    schedulers = build_schedulers(trial_config, optimizer,
                                  steps_per_epoch=len(loaders.train))

    val_metric_history = []

    for epoch in tqdm(range(config.num_epochs), desc=f'Train {config.num_epochs} epochs'):
        train_epoch(setup, loaders.train,
                    criterion, optimizer, schedulers, trainable_params,
                    None, trial_config, epoch, device)
        schedulers.step_epoch()
        if loaders.val is not None:
            val_metrics_dict = validate_shrunk(setup, loaders.val, trial_config, 'val',
                                               None, epoch, device)
            val_metric = float(val_metrics_dict[config.monitor_metric])
            val_metric_history.append(val_metric)

            # the study is created with a MedianPruner when config.prune is set,
            # but a pruner only ever acts on trials that report and then ask -
            # without these two lines `prune: True` did nothing at all
            trial.report(val_metric, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    # the trial is scored on validation; the test pass is reported so the best
    # trial's generalisation is visible in the study rather than having to be
    # re-run by hand afterwards
    if loaders.test is not None:
        test_metrics = validate_shrunk(setup, loaders.test, trial_config, 'test',
                                       None, config.num_epochs - 1, device)
        trial.set_user_attr('test_metrics',
                            {name: float(value) for name, value in test_metrics.items()})

    return mean_of_top_k(val_metric_history, k=3, mode=config.mode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Optuna parser")
    parser.add_argument("-pc", "--path2config", type=str,
                        default=str(get_repo_root() / "configs" / "optuna" / "pad1_sgd.yaml"),
                        help="The path to the yaml config file")
    args = parser.parse_args()

    config = load_config(args.path2config)

    study_name = config.study_name

    storage_dir_path = get_repo_root() / "optuna_dbs"
    storage_dir_path.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{storage_dir_path}/{study_name}.db",
    )
    pruner = None
    if config.prune:
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=10, n_warmup_steps=10, interval_steps=10
        )
    study = optuna.create_study(
        storage=storage,
        study_name=study_name,
        pruner=pruner,
        direction='maximize' if config.mode == 'max' else 'minimize',
        load_if_exists=True
    )

    study.optimize(partial(objective, config=config), n_trials=config.nbr_trials)

    print(study.best_params)
