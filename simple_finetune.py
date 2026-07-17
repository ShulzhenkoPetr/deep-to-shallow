from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.optim as optim

from datetime import datetime
from tqdm import tqdm
import wandb
from datasets.cifar10 import get_cifar10

import fold
from utils import load_config, AverageMeter, check_diff, set_seed, freeze_model, \
    select_blocks, get_test_scores, acc_fn, acc_fn_from_logits, ModelCheckpoint, \
    CompoundCELoss, BlockwithRes, DepthSeparableConv, CompoundTemperatureCELoss, BlockWithAMap, AMapTempLoss, \
    upload_checkpoint, BlockWithSkip
# these imports are needed for loading padding_0 models:
from models.model_modules import Hook, ModifiedBasicBlock, ResNet_new, BasicBlock_new


class ModelCheckpoint:

    def __init__(self, is_ddp: bool = False) -> None:
        self.max_accuracy = 0
        self.best_epoch = 0
        self.best_state_dict = None
        self.is_ddp = is_ddp
        
    def update(self, test_accuracy, model, epoch):
        if test_accuracy >= self.max_accuracy:
            self.max_accuracy = test_accuracy
            self.best_epoch = epoch
            if self.is_ddp:
                self.best_state_dict = {k: v.cpu().clone() for k, v in model.module.state_dict().items()}
            else:
                self.best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    def load(self, model):
        if self.best_state_dict is None:
            raise ValueError("No best model to load. Call update() first.")

        if self.is_ddp:
            model.module.load_state_dict(self.best_state_dict)
        else:
            model.load_state_dict(self.best_state_dict)


def main():

    # === Config ===
    config = {
        "data": '/home/pshulzhenko/prim2024_depth_compression/fusing_layers/data/',
        "workers": 10,
        "distributed": False,
        "epochs": 25,
        "batch_size": 32,
        "lr": 1e-4,
        "checkpoint_path": '/raid/petro/SmallestValues/Resnet18_cifar10/onlySumWeight_EGPP/model/iteration_4_idenlayer_4',
        "project": "simple-finetuning",
        "milestones": [5, 10, 15],
        "gamma": 0.1
    }
    run_name = datetime.now().strftime("%H:%M:%S")
    config['save_path'] = config['checkpoint_path'] + f'{run_name}_finetuned.pt'

    # === Init wandb ===
    wandb.init(project=config["project"], config=config, name='SumWeight_iter4_4')

    # === Load Dataloaders ===
    
    train_loader, valid_dataloader, test_loader, num_classes, dataset_labels = get_cifar10(
                SimpleNamespace(**config), size_train_set=0.9, 
                get_train_sampler=False, transform_train=True)

    # === Load Model from Checkpoint ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(config["checkpoint_path"], weights_only=False)
    model.to(device)

    model_checkpoint = ModelCheckpoint(is_ddp=False)

    # === Loss and Optimizer ===
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=config["milestones"],
        gamma=config["gamma"]
    )

    # === Accuracy Function ===
    def accuracy(preds, labels):
        _, pred_class = torch.max(preds, 1)
        return (pred_class == labels).float().mean()
    

    # === Initial Evaluation ===
    model.eval()
    initial_test_loss, initial_test_acc = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            initial_test_loss += loss.item()
            initial_test_acc += accuracy(outputs, labels).item()

    initial_test_loss /= len(test_loader)
    initial_test_acc /= len(test_loader)

    wandb.log({
        "initial_test_loss": initial_test_loss,
        "initial_test_accuracy": initial_test_acc
    })
    print(f"Initial Test Accuracy: {initial_test_acc:.4f}, Loss: {initial_test_loss:.4f}")

    # === Training Loop ===
    for epoch in tqdm(range(config["epochs"])):
        model.train()
        train_loss, train_acc = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_acc += accuracy(outputs, labels).item()

        train_loss /= len(train_loader)
        train_acc /= len(train_loader)

        scheduler.step()

        # === Validation ===
        model.eval()
        test_loss, test_acc = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                test_loss += loss.item()
                test_acc += accuracy(outputs, labels).item()

        test_loss /= len(test_loader)
        test_acc /= len(test_loader)

        # === Log to wandb ===
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "test_loss": test_loss,
            "test_accuracy": test_acc
        })

        model_checkpoint.update(test_acc, model, epoch=epoch)

        print(f"Epoch {epoch+1}/{config['epochs']} - "
            f"Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
        
    
    best_state_dict = model_checkpoint.best_state_dict

    # === Save Model ===
    torch.save(best_state_dict, config["save_path"])
    print(f"Model saved to {config['save_path']}")


if __name__ == '__main__':
    main()


