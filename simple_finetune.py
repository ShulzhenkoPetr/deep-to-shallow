"""
Plain (non layer-merging) fine-tuning baseline.

Loads a checkpoint and fine-tunes the whole model on CIFAR-10 with plain
cross-entropy - the "just fine-tune it" comparison point for the layer-merging
method in kd_train.py.

Checkpoints are selected on the *validation* split and the test set is touched
once, at the end. This matters because it is a baseline: selecting on test, as
this script used to, tunes the baseline on the set it is scored on and biases
the comparison in its favour. Checkpointing goes through the same
``utils.ModelCheckpoint`` the main loop uses, so the two produce checkpoint
directories with the same shape.

The settings live in ``configs/finetune/simple_finetune.yaml`` like every other
run in this repo. They used to be a dict inside ``main()``, which is how a
placeholder checkpoint path and the wandb run name of somebody's fourth
iteration ended up shipped in the source of the paper's baseline.
"""
import argparse
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.optim as optim

from datetime import datetime
from tqdm import tqdm
import wandb

from deep_to_shallow.paths import get_repo_root
from deep_to_shallow.datasets.cifar10 import get_cifar10
from deep_to_shallow.utils import ModelCheckpoint, acc_fn_from_logits, load_config


MONITOR_METRIC = 'val/accuracy'
DEFAULT_CONFIG = get_repo_root() / 'configs' / 'finetune' / 'simple_finetune.yaml'


def evaluate(model, dataloader, criterion, device):
    """Mean loss and accuracy over a dataloader."""
    model.eval()
    total_loss, total_acc, nbr_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            total_acc += acc_fn_from_logits(outputs, labels).item()
            nbr_batches += 1

    return total_loss / nbr_batches, total_acc / nbr_batches


def main(config_path=DEFAULT_CONFIG):

    # === Config ===
    config = load_config(str(config_path))
    run_name = config.run_name or datetime.now().strftime("%H:%M:%S")
    config.save_path = f'{config.saving_path.rstrip("/")}/{run_name}_finetuned'

    # === Init wandb ===
    wandb.init(project=config.project, config=dict(config), name=run_name)

    # === Load Dataloaders ===

    train_loader, valid_dataloader, test_loader, _, _ = get_cifar10(
                SimpleNamespace(**config), size_train_set=0.9, transform_train=True)

    # === Load Model from Checkpoint ===
    # torch.load(weights_only=False) unpickles, which executes whatever the file
    # says to. checkpoint_path is yours to choose - see the README.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(config.checkpoint_path, weights_only=False)
    model.to(device)

    model_checkpoint = ModelCheckpoint(
        monitor=MONITOR_METRIC,
        output_path=config.save_path,
        top_k=config.k_ckpts,
        mode='max',
        config=config,
    )
    model_checkpoint.save_config()

    # === Loss and Optimizer ===
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=float(config.lr))
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(config.milestones),
        gamma=config.gamma
    )

    # === Initial Evaluation ===
    initial_test_loss, initial_test_acc = evaluate(model, test_loader, criterion, device)
    wandb.log({
        "initial_test_loss": initial_test_loss,
        "initial_test_accuracy": initial_test_acc
    })
    print(f"Initial Test Accuracy: {initial_test_acc:.4f}, Loss: {initial_test_loss:.4f}")


    # === Training Loop ===
    for epoch in tqdm(range(config.epochs)):
        model.train()
        train_loss, train_acc = 0.0, 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_acc += acc_fn_from_logits(outputs, labels).item()

        train_loss /= len(train_loader)
        train_acc /= len(train_loader)

        scheduler.step()

        # === Validation === (the test set is deliberately not looked at here)
        val_loss, val_acc = evaluate(model, valid_dataloader, criterion, device)

        # === Log to wandb ===
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        model_checkpoint.update({MONITOR_METRIC: val_acc}, model, epoch=epoch)

        print(f"Epoch {epoch+1}/{config.epochs} - "
            f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

    model_checkpoint.save_final(model, epoch)

    # === Test, once, on the final weights ===
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, device)
    wandb.log({"final_test_loss": final_test_loss, "final_test_accuracy": final_test_acc})
    print(f"Final Test Accuracy: {final_test_acc:.4f}, Loss: {final_test_loss:.4f}")

    print(f'Saved fine-tuned checkpoints:\n{model_checkpoint.summary()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plain fine-tuning baseline")
    parser.add_argument("-pc", "--path2config", type=str, default=str(DEFAULT_CONFIG),
                        help="The path to the yaml config file")
    main(parser.parse_args().path2config)
