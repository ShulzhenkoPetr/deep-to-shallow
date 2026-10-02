"""The three root-level scripts, run end to end on generated data.

None of them was executed by a test before. `optuna_optimize.objective` in
particular contains the `trial.report` / `should_prune` block that makes
`prune: True` mean anything, and `simple_finetune` contains the validation-based
checkpoint selection - both added without ever being run.

`optuna` is an optional dependency here. The skip sits on the two tests that
need it, not at module scope where it used to: from there it took
`test_simple_finetune_*` and `test_kd_train_*` down with it, and the suite still
reported green with the whole module silently dropped.
"""
import sys

import pytest
import torch

from deep_to_shallow.paths import get_repo_root
from deep_to_shallow.synthetic import linearized_resnet

from conftest import load_shipped_config

sys.path.insert(0, str(get_repo_root()))

def _has_optuna() -> bool:
    try:
        import optuna                                     # noqa: F401
        return True
    except ImportError:
        return False


needs_optuna = pytest.mark.skipif(not _has_optuna(),
                                  reason='optuna is an optional dependency')


@pytest.fixture
def objective_config(tmp_path):
    """The optuna search config, pointed at a synthetic Reference and FAKE data."""
    config = load_shipped_config('smoke')

    checkpoint_path = tmp_path / 'reference'
    torch.save(linearized_resnet(blocks=((2, 1),)), checkpoint_path)

    config.checkpoint_path = str(checkpoint_path)
    config.fake_num_samples = 8
    config.batch_size = 4
    config.num_epochs = 2
    config.mode = 'max'
    config.monitor_metric = 'val/avg_correspondence_Acc'
    config.metric_names = ['avg_correspondence_Acc']
    config.optimizer_name = 'SGD'
    return config


def _objective():
    import optuna_optimize
    return optuna_optimize.objective


@needs_optuna
def test_the_optuna_objective_runs_and_returns_a_score(objective_config):
    import optuna

    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: _objective()(trial, config=objective_config), n_trials=1)

    assert len(study.trials) == 1
    assert study.best_value is not None


@needs_optuna
def test_the_objective_reports_every_epoch_so_pruning_can_happen(objective_config):
    """`prune: True` does nothing unless the objective reports and then asks."""
    import optuna

    reported = []

    class RecordingTrial:
        """A trial that records reports and prunes the moment it is asked."""

        def __init__(self):
            self.number = 0
            self.user_attrs = {}

        def suggest_float(self, name, low, high, log=False):
            return low

        def suggest_categorical(self, name, choices):
            return choices[0]

        def set_user_attr(self, key, value):
            self.user_attrs[key] = value

        def report(self, value, step):
            reported.append((step, value))

        def should_prune(self):
            return True

    with pytest.raises(optuna.TrialPruned):
        _objective()(RecordingTrial(), config=objective_config)

    assert reported, 'the objective never called trial.report, so nothing can prune'
    assert reported[0][0] == 0


@needs_optuna
def test_the_objective_honours_dataset_name(objective_config, monkeypatch):
    """It used to call get_cifar10 directly, so dataset_name was silently ignored.

    The config test asserts dataset_name is a real dataset; nothing asserted the
    search would use it, and `FAKE` in the config meant CIFAR-10 on disk.
    """
    import optuna_optimize

    seen = {}
    real = optuna_optimize.get_dataloaders

    def recording(config, **kwargs):
        seen['dataset_name'] = config.dataset_name
        return real(config, **kwargs)

    monkeypatch.setattr('optuna_optimize.get_dataloaders', recording)

    class OneTrial:
        number = 0

        def suggest_float(self, name, low, high, log=False):
            return low

        def suggest_categorical(self, name, choices):
            return choices[0]

        def set_user_attr(self, key, value):
            pass

        def report(self, value, step):
            pass

        def should_prune(self):
            return False

    _objective()(OneTrial(), config=objective_config)

    assert seen['dataset_name'] == 'FAKE'


# --- kd_train, the entrypoint that implements the paper's method -------------

def test_kd_train_runs_the_smoke_config_end_to_end(resnet_config, device):
    """The main script was exercised only by running the smoke config by hand.

    `run` takes the logger as an argument, so this needs no wandb account and no
    network: the whole pipeline runs with a no-op logger.
    """
    import kd_train

    resnet_config.num_epochs = 1
    trained = kd_train.run(resnet_config, logger=None, device=device)

    assert trained is not None
    assert any(p.requires_grad for p in trained.parameters())


def test_kd_train_points_at_a_config_that_exists():
    import kd_train

    config_path = get_repo_root() / 'configs' / 'hydra' / f'{kd_train.DEFAULT_CONFIG}.yaml'
    assert config_path.exists(), (
        f'kd_train defaults to {kd_train.DEFAULT_CONFIG!r}, which is not a shipped config')


# --- simple_finetune, the plain fine-tuning baseline -------------------------

def test_simple_finetune_selects_on_validation():
    """The baseline must not be tuned on the set it is scored on."""
    import simple_finetune

    assert simple_finetune.MONITOR_METRIC.startswith('val/'), (
        'simple_finetune must select checkpoints on validation, not test')

    source = (get_repo_root() / 'simple_finetune.py').read_text()
    update_call = [line for line in source.splitlines() if 'model_checkpoint.update' in line]
    assert update_call, 'no checkpoint update found'
    assert 'val_acc' in update_call[0], (
        f'checkpoints are selected on {update_call[0].strip()!r}, not on validation accuracy')


def test_simple_finetune_reads_its_settings_from_a_config_file():
    """They used to be a dict inside main(), one leftover run name and all."""
    from deep_to_shallow.utils import load_config
    import simple_finetune

    assert simple_finetune.DEFAULT_CONFIG.exists()
    config = load_config(str(simple_finetune.DEFAULT_CONFIG))

    for key in ('data', 'epochs', 'batch_size', 'lr', 'checkpoint_path',
                'milestones', 'gamma', 'k_ckpts', 'saving_path', 'project'):
        assert key in config, f'simple_finetune.yaml does not set {key!r}'

    assert config.run_name is None, (
        'run_name should default to the start time, not to a name from one experiment')


def test_simple_finetune_evaluate_matches_a_hand_computed_accuracy(device):
    import simple_finetune

    class TwoBatches:
        def __iter__(self):
            # logits that argmax to [0, 1]; labels [0, 0] -> 50% accuracy each batch
            yield torch.tensor([[2.0, 0.0], [0.0, 2.0]]), torch.tensor([0, 0])
            yield torch.tensor([[2.0, 0.0], [0.0, 2.0]]), torch.tensor([0, 0])

    model = torch.nn.Identity()
    loss, accuracy = simple_finetune.evaluate(
        model, TwoBatches(), torch.nn.CrossEntropyLoss(), device)

    assert accuracy == pytest.approx(0.5)
    assert loss > 0
