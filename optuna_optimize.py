import argparse 
from functools import partial
from tqdm import tqdm
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn.functional import softmax
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import StepLR, MultiStepLR, LambdaLR
import optuna

from kd_train import kd_setup_models, train_epoch, validate_student
from utils import load_config, set_seed, mean_of_top_k, CompoundCELoss, CompoundTemperatureCELoss, AMapTempLoss
from datasets.cifar10 import get_cifar10
# these imports are needed for loading padding_0 models:
from models.model_modules import Hook, ModifiedBasicBlock 


def objective(trial, config):
    
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup models
    base_model, target_model, student_model, _ = kd_setup_models(config)
    train_dataloader, val_dataloader, test_dataloader, _, _ = get_cifar10(
        config, size_train_set=0.9, 
        get_train_sampler=False, transform_train=True
    )

    kd_ce_w = trial.suggest_float('kd_ce_w', 1.0, 2.0)
    gt_ce_w = trial.suggest_float('gt_ce_w', 0.1, 2.0)
    # criterion = CompoundCELoss(
    #         kd_ce_w=kd_ce_w,
    #         gt_ce_w=gt_ce_w,
    # )

    T = trial.suggest_categorical("T", [2, 5, 7, 10])

    # criterion = CompoundTemperatureCELoss(
    #     T=T,
    #     kd_ce_w=kd_ce_w,
    #     gt_ce_w=gt_ce_w,
    # )

    temp_loss_w = 1.0
    am_loss_w = trial.suggest_float('am_loss_w', 0, 0.5)
    amap_cfg = {
        "T": T,
        "kd_ce_w": kd_ce_w,
        "gt_ce_w": gt_ce_w,
        "temp_loss_w": temp_loss_w,
        "am_loss_w": am_loss_w
    }
    criterion = AMapTempLoss(SimpleNamespace(**amap_cfg))

    lr = trial.suggest_float("learning_rate", 1e-2, 1e-1, log=True)
    # weight_decay = trial.suggest_float('w_decay', 1e-5, 1e-3, log=True)
    weight_decay = 1e-4
    if config.optimizer_name == 'Adam':
        beta_0 = trial.suggest_float('adam_beta_0', 0.5, 0.9999)
        beta_1 = trial.suggest_float('adam_beta_1', 0.5, 0.9999)
        is_amsgrad = trial.suggest_categorical("is_amsgrad", [True, False])

        optimizer = torch.optim.Adam(
            params=student_model.parameters(), 
            lr=lr,
            betas=(beta_0, beta_1),
            eps=1e-5,
            weight_decay=weight_decay,
            amsgrad=is_amsgrad
        )
    else:
        momentum = 0.9
        # momentum = trial.suggest_float('momentum', 0.2, 0.8)
        # dampening = trial.suggest_float('dampening', 0.0, 1.0)
        # is_nesterov = trial.suggest_categorical("is_nesterov", [True, False])
        is_nesterov = False
        optimizer = torch.optim.SGD(
            params=student_model.parameters(), 
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            # dampening=dampening,
            nesterov=is_nesterov
        )
    
    # step_size = trial.suggest_int("sch_step", 10, 150, step=20)
    # gamma = trial.suggest_float("sch_gamma", 1e-2, 0.9)
    step_size = 100
    gamma = 0.1
    step_scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    def warmup_lr(batch_i, nbr_warmup_batches=300):
        if batch_i < nbr_warmup_batches:
            return (batch_i + 1) / nbr_warmup_batches
        return 1.0
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=partial(warmup_lr, nbr_warmup_batches=config.nbr_warmup_batches))

    val_metric_history = []

    for epoch in tqdm(range(config.num_epochs), desc=f'Train {config.num_epochs} epochs'):
        train_epoch(target_model, student_model, train_dataloader, 
                    criterion, optimizer, warmup_scheduler, 
                    None, config, epoch, device)
        step_scheduler.step()
        if val_dataloader is not None:
            val_metrics_dict = validate_student(target_model, student_model, val_dataloader, config, 'val', None, epoch, device)
            val_metric_history.append(val_metrics_dict[config.monitor_metric])

    return mean_of_top_k(val_metric_history, k=3, mode=config.mode)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Optuna parser")
    parser.add_argument("-pc", "--path2config", type=str, 
                        help="The path tot yaml config file")
    # parser.add_argument("-n", "--nbr_trials", type=int, 
    #                     help="Number of trials")
    # parser.add_argument("-p", "--prune", action='store_true', 
    #                     help="Prune trials")
    args = parser.parse_args()

    config = load_config(args.path2config)

    study_name = config.study_name

    storage_dir_path = '/home/pshulzhenko/fusing_layers/optuna_dbs/'
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{storage_dir_path}/{study_name}.db",
    )
    if config.prune:
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=10, n_warmup_steps=10, interval_steps=10
        )
    study = optuna.create_study(
        storage=storage, 
        study_name=study_name,
        pruner=pruner,
        direction='maximize' if config.mode=='max' else 'minimize',
        load_if_exists=True
    )
    
    study.optimize(partial(objective, config=config), n_trials=config.nbr_trials)

    print(study.best_params)