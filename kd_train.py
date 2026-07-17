import argparse
from functools import partial
from typing import Dict, List, Tuple, Callable
from tqdm import tqdm
import numpy as np
import torch
from torch import nn
from torch.nn.functional import softmax
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import StepLR, MultiStepLR, LambdaLR, OneCycleLR
from torch.profiler import profile, ProfilerActivity
import wandb

import omegaconf
from omegaconf import DictConfig, OmegaConf
import hydra

import fold
from utils import load_config, AverageMeter, check_diff, set_seed, freeze_model, \
    select_blocks, get_test_scores, acc_fn, acc_fn_from_logits, ModelCheckpoint, \
    CompoundCELoss, BlockwithRes, DepthSeparableConv, CompoundTemperatureCELoss, BlockWithAMap, AMapTempLoss, \
    upload_checkpoint, BlockWithSkip
# these imports are needed for loading padding_0 models:
from models.model_modules import Hook, ModifiedBasicBlock, ResNet_new, BasicBlock_new
from datasets.cifar10 import get_cifar10
from datasets.pacs import get_pacs
from datasets.tinet import get_tinet
from datasets.vlcs import get_vlcs
from datasets.utils import get_random_data


def get_analytical_conv(model, layer_nbr, block_nbr, device, is_with_second_batch=False):
    selected_blocks = select_blocks(model, layer_nbr, block_nbr)
    fused_selected_blocks = [fold.fuse_conv_and_bn(t[0], t[1], device) if i == 0 or is_with_second_batch else t[0]
                                        for i, t in enumerate(selected_blocks)]

    return fold.calculate_equivalent_convolutional_layer(*fused_selected_blocks, device=device)

def get_analytical_weights(model, layer_nbr, block_nbr, device, is_with_second_batch=False) -> Tuple:
    conv = get_analytical_conv(model, layer_nbr, block_nbr, device, is_with_second_batch)
    return conv.weight, conv.bias


def kd_setup_models(config: Dict) -> Tuple:
    set_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # torch.serialization.add_safe_globals([ResNet])
    base_model = torch.load(config.checkpoint_path, weights_only=False).to(device)
    freeze_model(base_model)
    if hasattr(config, 'change_ReLU_to_identity') and config.change_ReLU_to_identity:
        b = getattr(base_model, f'layer{config.layer_nbr}')[config.block_nbr]
        b.relu1 = nn.Identity()

    if config.is_end2end_model:
        target_model = base_model
            
        if config.is_with_padding == 0:
            analytical_w_b = get_analytical_weights(
                target_model, config.layer_nbr, 
                config.block_nbr, device, 
                is_with_second_batch=not config.is_with_bn2_in_student
            )
        else:
            analytical_w_b = None

        student_model = torch.load(config.checkpoint_path, weights_only=False).to(device)
        freeze_model(student_model)
        
        if config.model_name == 'ResNet':
            print('CONFIG LAYER AND BLOCK: ', config.layer_nbr, type(config.layer_nbr), config.block_nbr)
            if not isinstance(config.layer_nbr, (list, tuple, omegaconf.listconfig.ListConfig)):
                config.layer_nbr = [config.layer_nbr]
            if not isinstance(config.block_nbr, (list, tuple, omegaconf.listconfig.ListConfig)):
                config.block_nbr = [config.block_nbr]

            for layer_i, block_i in zip(config.layer_nbr, config.block_nbr):
                layer_to_replace = getattr(student_model, f'layer{layer_i}')
                in_channels = layer_to_replace[block_i].conv1.in_channels
                out_channels = layer_to_replace[block_i].conv2.out_channels

                second_bn = layer_to_replace[block_i].bn2 if config.is_with_bn2_in_student else nn.Identity()
                downsample = layer_to_replace[block_i].downsample if hasattr(layer_to_replace[block_i], 'downsample') else None
                # student_block = nn.Sequential(
                #     nn.Conv2d(
                #         in_channels=in_channels, 
                #         out_channels=out_channels, 
                #         kernel_size=(config.kernel_size, config.kernel_size), 
                #         padding=config.student_padding, 
                #         stride=1,
                #         bias=True
                #     ),
                #     second_bn,
                #     nn.ReLU()
                # ).to(device)
                if config.is_depthseparableconv:
                    student_block = BlockwithRes(
                        conv=DepthSeparableConv(
                            in_channels, out_channels, 
                            config.kernel_size, config.student_padding
                        ),
                        bn=second_bn,
                        add_relu=config.add_relu,
                        downsample=downsample
                    ).to(device) # ReLU is already in BlockWithRes
                else:
                    
                    student_block = BlockwithRes(
                        conv=nn.Conv2d(
                            in_channels=in_channels, 
                            out_channels=out_channels, 
                            kernel_size=(config.kernel_size, config.kernel_size), 
                            padding=config.student_padding, 
                            stride=1,
                            bias=True
                        ),
                        bn=second_bn,
                        add_relu=config.add_relu,
                        downsample=downsample
                    ).to(device) # ReLU is already in BlockWithRes

                if config.is_with_AMap_loss:
                    # Change block type in Teacher model
                    target_layer = getattr(target_model, f'layer{layer_i}')
                    target_layer[block_i] = BlockWithAMap(target_layer[block_i])
                    freeze_model(target_model)

                    student_block = BlockWithAMap(student_block)

                layer_to_replace[block_i] = student_block

                # layer_to_replace[config.block_nbr][0].requires_grad = True # Just to ensure grad
                # layer_to_replace[config.block_nbr][1].requires_grad = False
        elif config.model_name == 'VGG':
            layers = list(student_model.features.children())

            if not isinstance(config.identity_i, (list, tuple, omegaconf.listconfig.ListConfig)):
                config.identity_i = [config.identity_i]
            for i, idx in enumerate(config.identity_i):
                idx -= i * 3 # upd of Identity position after previous deletions
                in_channels = layers[idx - 2].in_channels
                out_channels = layers[idx + 1].out_channels

                if config.is_depthseparableconv:
                    del layers[idx - 2: idx + 2]
                    layers.insert(
                        idx - 2, 
                        DepthSeparableConv(
                            in_channels, out_channels, 
                            config.kernel_size, config.student_padding
                        ).to(device)
                    )
                else:
                    new_conv = nn.Conv2d(
                        in_channels=in_channels, 
                        out_channels=out_channels, 
                        kernel_size=(config.kernel_size, config.kernel_size), 
                        padding=config.student_padding, 
                        stride=1,
                        bias=True
                    ).to(device)
    
                    if config.init_mean and in_channels == out_channels:
                        # get mean Ws for initialization
                        conv_bn_prev = fold.fuse_conv_and_bn(layers[idx - 2], layers[idx - 1], device)
                        # conv_bn_next = fold.fuse_conv_and_bn(layers[idx + 1], layers[idx + 2], device)
                        conv_next = layers[idx + 1]
                        mean_weight = (conv_bn_prev.weight + conv_next.weight) / 2
                        # TODO check for bias existence
                        mean_bias = (conv_bn_prev.bias + conv_next.bias) / 2
                        
                        with torch.no_grad():
                            new_conv.weight.copy_(mean_weight)
                            new_conv.bias.copy_(mean_bias)
                    
                    elif config.init_w_diff_nbr_channels:
                        # get mean Ws for initialization
                        conv_bn_prev = fold.fuse_conv_and_bn(layers[idx - 2], layers[idx - 1], device)
                        # conv_bn_next = fold.fuse_conv_and_bn(layers[idx + 1], layers[idx + 2], device)
                        conv_next = layers[idx + 1]
                        mean_weight = (conv_bn_prev.weight + conv_next.weight.mean(dim=1, keepdim=True)) / 2
                        mean_bias = (conv_bn_prev.bias + conv_next.bias) / 2
                        
                        with torch.no_grad():
                            new_conv.weight.copy_(mean_weight)
                            new_conv.bias.copy_(mean_bias)
                    
                    new_conv.weight.requires_grad = True
                    new_conv.bias.requires_grad = True

                    del layers[idx - 2: idx + 2]
                    layers.insert(
                        idx - 2, 
                        new_conv
                    )
                
                if config.is_with_AMap_loss:
                    student_activation = BlockWithAMap(layers[idx])
                    del layers[idx]
                    layers.insert(idx, student_activation)
                    config.student_am_i.append(idx)

                    
            student_model.features = nn.Sequential(*layers)

            if config.is_with_AMap_loss:
                # Change block type in Teacher model
                teacher_layers = list(target_model.features.children())
                for t_i in config.teacher_am_i:
                    target_activation = BlockWithAMap(teacher_layers[t_i])
                    del teacher_layers[t_i]
                    teacher_layers.insert(t_i, target_activation)

                target_model.features = nn.Sequential(*teacher_layers)
                freeze_model(target_model)

            student_am_i = sorted(list(set(config.student_am_i)))
            print(student_am_i)
            print(config.teacher_am_i)
        
        elif config.model_name == 'MobileNetv2':
            layers = list(student_model.features.children())
            # if not isinstance(config.identity_i, (list, omegaconf.listconfig.ListConfig)):
            #     config.identity_i = [config.identity_i]
            for inv_idx, conv_idx in config.identity_i:
                inv_block = layers[inv_idx]
                
                if isinstance(inv_block, BlockWithSkip):
                    use_res_connect = True
                    inv_layers = list(inv_block.block.children())
                elif isinstance(inv_block, nn.Sequential):
                    use_res_connect = False
                    inv_layers = list(inv_block.children())
                else:
                    use_res_connect = inv_block.use_res_connect
                    inv_layers = list(inv_block.conv.children())
                
                # if len(inv_layers) == 5: # We've already onced merged this block
                #     in_channels = inv_layers[0].in_channels
                #     stride = inv_layers[0].stride
                # else:
                #     in_channels = inv_layers[conv_idx][0].in_channels
                #     stride = inv_layers[conv_idx][0].stride

                if len(inv_layers) == 5: # We've already onced merged this block
                    in_channels = inv_layers[0].in_channels
                    stride = max(inv_layers[0].stride[0], inv_layers[-2].stride[0])
                    out_channels = inv_layers[-2].out_channels

                elif len(inv_layers) == 4 and conv_idx == 0:
                    in_channels = inv_layers[0][0].in_channels
                    stride = max(inv_layers[0][0].stride[0], inv_layers[1][0].stride[0])
                    out_channels = inv_layers[1][0].out_channels
                else:
                    in_channels = inv_layers[conv_idx][0].in_channels
                    stride = max(inv_layers[conv_idx][0].stride[0], inv_layers[conv_idx+1].stride[0])
                    out_channels = inv_layers[conv_idx+1].out_channels
                    
                new_dws_conv = DepthSeparableConv(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3, padding=1, stride=stride
                )

                # # Initialize with fused Conv+BN weights if applicable
                # if inv_idx == 1 or (len(inv_layers) == 4 and conv_idx == 1):
                #     conv_bn_depthwise = fold.fuse_conv_and_bn(layers[idx - 2], layers[idx - 1], device)
                #     conv_bn_pointwise = fold.fuse_conv_and_bn(layers[idx - 2], layers[idx - 1], device)
                    
                #     with torch.no_grad():
                #         new_conv.weight.copy_(mean_weight)
                #         new_conv.bias.copy_(mean_bias)

                if len(inv_layers) == 4 and conv_idx == 0:
                    new_dws_conv = nn.Sequential(
                        new_dws_conv,
                        inv_layers[-3][1],
                        inv_layers[-3][2],
                        inv_layers[-2],
                        inv_layers[-1]
                    )
                elif len(inv_layers) == 4 and conv_idx == 1:
                    new_dws_conv = nn.Sequential(
                        inv_layers[0],
                        new_dws_conv
                    )
                        
                if use_res_connect:
                    new_dws_conv = BlockWithSkip(new_dws_conv)
                
                del layers[inv_idx]
                layers.insert(inv_idx, new_dws_conv.to(device))
            
            student_model.features = nn.Sequential(*layers)

        elif config.model_name == 'SwinT':
            layers = list(student_model.features.children())

            layer = layers[config.layer_i]
            block_layers = list(layer.children())[config.block_i]
            mlp = block_layers.mlp
            in_feats = mlp[0].in_features
            out_feats = mlp[3].out_features

            block_layers.mlp = torch.nn.Linear(in_features=in_feats, out_features=out_feats).to(device)

            student_model.features = nn.Sequential(*layers)

        else:
            raise NotImplementedError('This model type is not supported')
    else:
        selected_base_blocks = select_blocks(base_model, config.layer_nbr, config.block_nbr)
        in_channels = selected_base_blocks[0][0].in_channels
        out_channels = selected_base_blocks[-1][0].out_channels
        fused_selected_base_blocks = [fold.fuse_conv_and_bn(t[0], t[1], device) 
                                      for t in selected_base_blocks]
        target_model = nn.Sequential(
            *fused_selected_base_blocks
        ).to(device)

        freeze_model(target_model)

        student_model = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels, 
                out_channels=out_channels, 
                kernel_size=(config.kernel_size, config.kernel_size), 
                padding=config.student_padding, 
                stride=1,
                bias=True
            )
        ).to(device)
    
    return base_model, target_model, student_model, analytical_w_b


@hydra.main(version_base=None, config_path="./configs/hydra/", config_name="cifar_resnet")
def kd_setup(config: Dict) -> None:
    print(config.exp_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_model, target_model, student_model, analytical_w_b = kd_setup_models(config)

    # print(target_model)
    # print(student_model)

    for n, p in student_model.named_parameters():
        print(n, p.requires_grad)

    logger = wandb.init(
        project=config.project_name,
        # entity="petr-shuzlhenko",
        name=config.exp_name        
    )

    get_test_scores(base_model, student_model, config, device, logger)

    trained_student = kd_train(target_model, student_model, analytical_w_b, config, device, logger)    

    # trained_student = upload_checkpoint(trained_student, config)

    if config.is_end2end_model:
        distilled_model = trained_student
    else:
        distilled_model = torch.load(config.checkpoint_path, weights_only=False).to(device)
        layer_to_replace = getattr(distilled_model, f'layer{config.layer_nbr}')
        # Add ReLu after conv 5x5
        # trained_student.add_module('relu', nn.ReLU())
        layer_to_replace[config.block_nbr] = trained_student

        print(distilled_model.layer2)

    get_test_scores(base_model, distilled_model, config, device, logger)

    logger.finish()


def kd_train(target_model: nn.Module, student_model: nn.Module, analytical_w_b: Tuple, config: Dict, device, logger) -> None:
    
    set_seed(config.seed)

    if config.is_end2end_model:
        if config.dataset_name == 'CIFAR':
            train_dataloader, val_dataloader, test_dataloader, _, _ = get_cifar10(
                config, size_train_set=0.9, 
                get_train_sampler=False, transform_train=True
            )
        elif config.dataset_name == 'PACS':
            train_dataloader, val_dataloader, test_dataloader, _, _ = get_pacs(
                config,
                get_train_sampler=False, transform_train=True
            )
        elif config.dataset_name == 'TINET':
            train_dataloader, val_dataloader, test_dataloader = get_tinet(
                config,
                get_train_sampler=False, transform_train=True
            )
        elif config.dataset_name == 'VLCS':
            train_dataloader, val_dataloader, test_dataloader = get_vlcs(
                config
            )
        else:
            raise NotImplementedError('No such dataset')
    else:
        train_dataloader, val_dataloader, test_dataloader = get_random_data(
            config.num_train_batches, config.batch_size, 
            config.seed, student_model[0].in_channels, config.input_size
        )
    
    if config.criterion_name == 'AMapTempLoss':
        criterion = AMapTempLoss(
            config=config
        )
    elif config.criterion_name == 'CompoundTemperatureCE':
        criterion = CompoundTemperatureCELoss(
            T=config.T,
            kd_ce_w=config.kd_ce_w,
            gt_ce_w=config.gt_ce_w,
        )
    elif config.criterion_name == 'CompoundCE':
        criterion = CompoundCELoss(
            kd_ce_w=config.kd_ce_w,
            gt_ce_w=config.gt_ce_w,
        )
    elif config.criterion_name == 'CE':
        criterion = nn.CrossEntropyLoss(reduction='mean')
    else:
        criterion = nn.L1Loss(reduction='mean')

    if config.optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(
            params=student_model.parameters(), 
            lr=float(config.lr),
            betas=(0.9, 0.999),
            eps=1e-5,
            weight_decay=float(config.weight_decay)
        )
    else:
        optimizer = torch.optim.SGD(
            params=student_model.parameters(), 
            lr=float(config.lr),
            weight_decay=float(config.weight_decay),
            momentum=config.momentum
        )
    if config.scheduler_name == 'StepLR':
        step_scheduler = StepLR(optimizer, step_size=config.sch_step, gamma=config.sch_gamma)
        cycle_scheduler = None
    elif config.scheduler_name == 'OneCycleLR':
        cycle_scheduler = OneCycleLR(optimizer=optimizer, 
                                 max_lr=config.max_lr,
                                 steps_per_epoch=len(train_dataloader),
                                 epochs=config.num_epochs,
                                 )
    else: 
        step_scheduler, cycle_scheduler = None, None
    
    def warmup_lr(batch_i, nbr_warmup_batches=300):
        if batch_i < nbr_warmup_batches:
            return (batch_i + 1) / nbr_warmup_batches
        return 1.0
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=partial(warmup_lr, nbr_warmup_batches=config.nbr_warmup_batches))

    # saving_path = config.saving_path if config.saving_path.endswith('/') else config.saving_path + '/'
    # saving_path = saving_path + f'{config.dataset_name}/' + config.exp_name
    # model_checkpoint = ModelCheckpoint(
    #     monitor=config.monitor_metric, 
    #     student_layers_blocks=(config.layer_nbr, config.block_nbr),
    #     output_path=saving_path, 
    #     top_k=config.k_ckpts, 
    #     mode=config.ckpt_mode,
    #     config=config
    # )

    if analytical_w_b is not None:
        analytical_w_fn = nn.L1Loss(reduction='mean')

    cumulative_flops = 0

    for epoch in tqdm(range(config.num_epochs), desc=f'Train {config.num_epochs} epochs'):
        epoch_flops = train_epoch(target_model, student_model, train_dataloader, 
                    criterion, optimizer, warmup_scheduler, 
                    logger, config, epoch, device, cycle_scheduler=cycle_scheduler, track_flops=config.track_flops)
        
        cumulative_flops += epoch_flops
        if config.track_flops and logger is not None:
            logger.log({"Total_FLOPs": cumulative_flops, "Epoch": epoch})
        
        if config.scheduler_name == 'StepLR':
            step_scheduler.step()
        if val_dataloader is not None:
            val_metrics_dict = validate_student(target_model, student_model, val_dataloader, config, 'val', logger, epoch, device)
        
        if test_dataloader is not None and config.test_each_nbr_epochs > 0 and epoch % config.test_each_nbr_epochs == 0:
            test_metrics_dict = validate_student(target_model, student_model, test_dataloader, config, 'test', logger, epoch, device)

        if analytical_w_b is not None:
            for layer_i, block_i in zip(config.layer_nbr, config.block_nbr):
                student_layer = getattr(student_model, f'layer{layer_i}')
                student_block = student_layer[block_i]
                if hasattr(student_block, 'block'):
                    student_block = student_block.block

                if isinstance(student_block, nn.Sequential):
                    student_conv_w = student_block[0].weight.detach().cpu()
                    student_conv_b = student_block[0].bias.detach().cpu()
                else:
                    student_conv_w = student_block.conv.weight.detach().cpu()
                    student_conv_b = student_block.conv.bias.detach().cpu()
                mean_conv_w = analytical_w_fn(student_conv_w, analytical_w_b[0].cpu())
                mean_conv_b = analytical_w_fn(student_conv_b, analytical_w_b[1].cpu())
            
                logger.log({f'mean-L1-analytical-ws-l{layer_i}-b{block_i}': mean_conv_w, 
                            f'mean-L1-analytical-bias-l{layer_i}-b{block_i}': mean_conv_b})

        # model_checkpoint.update(val_metrics_dict, student_model, epoch)
        
    # model_checkpoint.save()
    
    # Test model
    if test_dataloader is not None:
        test_metrics_dict = validate_student(target_model, student_model, test_dataloader, config, 'test', logger, epoch, device)

    return student_model


def get_metric_fn(metric_name):
    if 'CE' in metric_name:
        return nn.CrossEntropyLoss(reduction='mean')
    elif 'L1' in metric_name:
        return nn.L1Loss(reduction='mean')
    elif 'Diff' in metric_name:
        return check_diff
    elif 'Acc' in metric_name:
        return acc_fn_from_logits
    else:
        raise NotImplementedError


def validate_student(
        target_model: nn.Module, 
        student_model: nn.Module, 
        val_dataloader: DataLoader, 
        config: Dict, 
        phase_type: str,
        logger: wandb,
        epoch: int,
        device) -> Dict:
    
    target_model.eval()
    student_model.eval()

    metrics_meters_list = [
        (get_metric_fn(name), AverageMeter(name=f'{phase_type}/{name}', logger=logger)) 
        for name in config.metric_names
    ]

    with torch.no_grad():
        for batch in val_dataloader:
            if len(batch) == 1:
                imgs = batch[0].to(device)
                proba_targets = False
            else:
                imgs, gt_classes = batch
                imgs = imgs.to(device, non_blocking=config.pin_memory)
                gt_classes = gt_classes.to(device, non_blocking=config.pin_memory)
                proba_targets = True

            targets = target_model(imgs)
            if proba_targets:
                targets = softmax(targets, dim=1)
            preds = student_model(imgs)

            for m_fn, m_meter in metrics_meters_list:
                if 'GT' in m_meter.name:
                    m_meter.update(m_fn(preds, gt_classes), n=preds.shape[0])
                elif 'AMap' in m_meter.name:
                    amap_diff = 0.0
                    for layer_i, block_i in zip(config.layer_nbr, config.block_nbr):
                        target_am = getattr(target_model, f'layer{layer_i}')[block_i].activation_map
                        student_am = getattr(student_model, f'layer{layer_i}')[block_i].activation_map
                        amap_diff += m_fn(target_am, student_am)
                    m_meter.update(amap_diff / len(config.layer_nbr), n=preds.shape[0])
                else:
                    m_meter.update(m_fn(preds, targets), n=preds.shape[0])

    if logger is not None:
        for m_fn, m_meter in metrics_meters_list:
            m_meter.log_average(epoch)

    res_metrics_dict = {m_meter.name: m_meter.avg for _, m_meter in metrics_meters_list}

    return res_metrics_dict


def train_epoch(
        target_model: nn.Module, 
        student_model: nn.Module, 
        train_dataloader: DataLoader, 
        criterion: Callable, 
        optimizer: Callable, 
        warmup_scheduler: Callable,
        logger: wandb,
        config: Dict,
        epoch: int,
        device,
        cycle_scheduler = None,
        track_flops = False) -> None:
    
    target_model.eval()
    student_model.eval()

    mse_meter = AverageMeter(name='train/avg_MAE_loss', logger=logger)
    
    # for batch in tqdm(train_dataloader, desc='Train epoch'):
    for batch_idx, batch in enumerate(train_dataloader):
        if len(batch) == 1:
            imgs = batch[0].to(device)
            proba_targets = False # TODO : refactor this logic. Maybe pass config
        else:
            imgs, gt_classes = batch
            imgs = imgs.to(device, non_blocking=config.pin_memory)
            gt_classes = gt_classes.to(device, non_blocking=config.pin_memory)
            proba_targets = True

        if track_flops and batch_idx == 0:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
                with_flops=True) as prof:
                
                with torch.no_grad():
                    target_logits = target_model(imgs)
                    if proba_targets:
                        targets = softmax(target_logits, dim=1)
                
                preds = student_model(imgs)

                optimizer.zero_grad()
                if config.criterion_name == 'AMapTempLoss':
                    target_ams, student_ams = [], []
                    if config.model_name == 'ResNet':
                        for layer_i, block_i in zip(config.layer_nbr, config.block_nbr):
                            target_ams.append(getattr(target_model, f'layer{layer_i}')[block_i].activation_map)
                            student_ams.append(getattr(student_model, f'layer{layer_i}')[block_i].activation_map)
                    elif config.model_name == 'VGG':
                        student_layers = list(student_model.features.children())
                        teacher_layers = list(target_model.features.children())
                        student_am_i = sorted(list(set(config.student_am_i)))
                        for s_i, t_i in zip(student_am_i, config.teacher_am_i):
                            target_ams.append(teacher_layers[t_i].activation_map)
                            student_ams.append(student_layers[s_i].activation_map)
                    loss = criterion(preds, target_logits, gt_classes, target_ams, student_ams)
                elif config.criterion_name == 'CompoundTemperatureCE':
                    loss = criterion(preds, target_logits, gt_classes)
                elif config.criterion_name == 'CompoundCE':
                    loss = criterion(preds, targets, gt_classes)
                else:
                    loss = criterion(preds, target_logits)
                loss.backward()
            
            flops_per_step = sum([evt.flops for evt in prof.key_averages()])
            steps_per_epoch = len(train_dataloader)
            epoch_flops = flops_per_step * steps_per_epoch
        
        else:
            epoch_flops = 0

            with torch.no_grad():
                target_logits = target_model(imgs)
                if proba_targets:
                    targets = softmax(target_logits, dim=1)
            
            preds = student_model(imgs)

            optimizer.zero_grad()
            if config.criterion_name == 'AMapTempLoss':
                target_ams, student_ams = [], []
                if config.model_name == 'ResNet':
                    for layer_i, block_i in zip(config.layer_nbr, config.block_nbr):
                        target_ams.append(getattr(target_model, f'layer{layer_i}')[block_i].activation_map)
                        student_ams.append(getattr(student_model, f'layer{layer_i}')[block_i].activation_map)
                elif config.model_name == 'VGG':
                    student_layers = list(student_model.features.children())
                    teacher_layers = list(target_model.features.children())
                    student_am_i = sorted(list(set(config.student_am_i)))
                    for s_i, t_i in zip(student_am_i, config.teacher_am_i):
                        target_ams.append(teacher_layers[t_i].activation_map)
                        student_ams.append(student_layers[s_i].activation_map)
                loss = criterion(preds, target_logits, gt_classes, target_ams, student_ams)
            elif config.criterion_name == 'CompoundTemperatureCE':
                loss = criterion(preds, target_logits, gt_classes)
            elif config.criterion_name == 'CompoundCE':
                loss = criterion(preds, targets, gt_classes)
            else:
                loss = criterion(preds, target_logits)
            loss.backward()

        if config.scheduler_name == 'OneCycleLR':
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=5.0)

        optimizer.step()
        warmup_scheduler.step()
        if cycle_scheduler is not None:
            cycle_scheduler.step()

        mse_meter.update(loss, imgs.shape[0])
    
    if logger is not None:
        mse_meter.log_average(epoch)
    
    return epoch_flops
    


if __name__ == '__main__':
    # parser = argparse.ArgumentParser(description="KD config parser")
    # parser.add_argument("-pc", "--path2config", type=str, 
    #                     help="The path to yaml config file")
    # args = parser.parse_args()

    # config = load_config(args.path2config)

    kd_setup()