import torch
import wandb
from torch import nn
from torch.profiler import profile, ProfilerActivity
import time
from enum import Enum
import glob
import os
# Model Variants
import csv
from statistics import mean, stdev
import argparse
import sys
from math import sqrt
from torch.autograd.profiler import record_function

# from datasets import get_dataset


def int2bool(i):
    i = int(i)
    assert i == 0 or i == 1
    return i == 1

def arg_parser():
    device_choices = [f'cuda:{i}' for i in range(torch.cuda.device_count())] + ['cpu']
    dataset_choices = ['CIFAR10', 'DTD', 'Flowers102', 'TinyInet', 'pacs', 'vlcs']
    arch_choices = ['resnet', 'Swin-T']
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--step', type=int, default=0, help='iteration step')
    parser.add_argument('--dataset', type=str, default='CIFAR10', choices=dataset_choices, help='dataset')
    parser.add_argument('--distributed', type=int2bool, default=0, help='distributed')
    parser.add_argument('--device', type=str, default='cuda:0', choices=device_choices, help='device')
    parser.add_argument('--arch', type=str, default='resnet', choices=arch_choices, help='architecture')
    parser.add_argument('--root', type=str, default='/raid/datasets', help='root directory')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--workers', type=int, default=4, help='number of workers')
    parser.add_argument('--mixup_alpha', type=float, default=0.8, help='mixup_alpha (default: 0.8)')
    parser.add_argument('--cutmix_alpha', type=float, default=1.0, help='cutmix_alpha (default: 1.0)')
    parser.add_argument('--use_v2', default=False, help='use_v2 (default: False)')
    config = parser.parse_args()
    return config


def evaluate_memory(path, input, device):
    with torch.inference_mode():
        with profile(activities=[ProfilerActivity.CUDA],profile_memory=True, record_shapes=True) as prof:
            model = torch.load(path, map_location=torch.device(device))
            out = model(input)

        time.sleep(3)
        for item in prof.key_averages():
            if item.key == '[memory]':
                usage = item.cuda_memory_usage
                return usage

        # f = open(f"{model_type}_memory_{input.shape[-1]}.txt", "a")
        # # f = open(f"Memory_test.txt", "a")
        # f.write(prof.key_averages().table())
        # f.close()

class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

def evaluate_speed(model, input):
    times = []
    with torch.inference_mode():
        for _ in range(110):
            start_time = time.time()
            
            _ = model(input)

            times.append(time.time()-start_time)
        
    # TODO remove first 10 times from times list
    return mean(times[10:]), stdev(times[10:])

def evaluate_flops(model, input):
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                # torch.profiler.ProfilerActivity.CUDA,
            ],
            with_flops=True) as prof:

            out = model(input)

        fw_flops = sum([int(evt.flops) for evt in prof.events()]) 

    return fw_flops/(10**6)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.val_list = []
        self.std = 0

    def update(self, val, num=1):
        self.val = val
        self.sum += val * num
        self.count += num
        self.avg = self.sum / self.count
        self.val_list.append((val,num))
        self.std = sqrt(sum([((v-self.std) ** 2)*n for v, n in self.val_list])/self.count)

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        # dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count
        
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)
        
        return fmtstr.format(**self.__dict__)
class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        
    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def evaluate_accuracy(val_loader, model, criterion, device, args, prefix = 'Test'):
    
    def run_validate(loader, base_progress=0):
        with torch.no_grad():
            end = time.time()
            for i, (images, target) in enumerate(loader):
                i = base_progress + i

                images = images.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                # compute output
                output = model(images)
                loss = criterion(output, target)

                # measure accuracy and record loss
                acc1, acc5 = accuracy(output, target, topk=(1, 5))
                losses.update(loss.item(), images.size(0))
                top1.update(acc1[0], images.size(0))
                top5.update(acc5[0], images.size(0))

                # measure elapsed time
                batch_time.update(time.time() - end)
                end = time.time()

                # if i % args.print_freq == 0:
                #     progress.display(i + 1)

    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    progress = ProgressMeter(
        len(val_loader) + (args.distributed and (len(val_loader.sampler) * args.world_size < len(val_loader.dataset))),
        [batch_time, losses, top1, top5],
        prefix=f'{prefix}: ')

    model.to(device)
    # switch to evaluate modetrain_classification
    model.eval()

    run_validate(val_loader)

    progress.display_summary()

    return top1.avg, top1.std, top5.avg, top5.std, losses.avg

def set_seed(seed):
    import random
    import os
    import numpy as np
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)

def memory_snapshot(files, input, device):
    file_prefix = 'MEM_SNAPSHOT'
    torch.cuda.memory._record_memory_history(max_entries=100000)
    
    # code to examine
    for path in files:
        model = torch.load(path, map_location=torch.device(device))
        out = model(input)

    try:
       torch.cuda.memory._dump_snapshot(f"{file_prefix}             .pickle")
    except Exception as e:
       print(f"Failed to capture memory snapshot {e}")
    
    torch.cuda.memory._record_memory_history(enabled=None)

def trace_handler(prof: torch.profiler.profile):
   # Prefix for file names.
   file_prefix = 'CAT_MEM'

   # Construct the trace file.
   prof.export_chrome_trace(f"{file_prefix}.json.gz")

   # Construct the memory timeline file.
   prof.export_memory_timeline(f"{file_prefix}.html", device="cuda:0")

def categorized_mem_profile(files, input, device):
    with torch.profiler.profile(
                                activities=[
                                    torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA,
                                ],
                                schedule=torch.profiler.schedule(wait=0, warmup=0, active=10, repeat=1),
                                record_shapes=True,
                                profile_memory=True,
                                with_stack=True,
                                on_trace_ready=trace_handler) as prof:
        for path in files:
            prof.step()
            
            with record_function("## load ##"):
               model = torch.load(path, map_location=torch.device(device))
            with record_function("## forward ##"):
               pred = model(input)

        #    with record_function("## backward ##"):
        #        loss_fn(pred, labels).backward()

        #    with record_function("## optimizer ##"):
        #        optimizer.step()
        #        optimizer.zero_grad(set_to_none=True)


def main(args, path, model_type, size, device):
    set_seed(0)
    
    model = torch.load(path, map_location=torch.device(device))

    # for size in [(1,3,224,224),(1,1,64,64)]:
    print(f'[{model_type}] Evaluate metrics for size: {size}')
    # criterion = nn.CrossEntropyLoss().to(device)
    # _, _, test_dataloader = get_dataset(args)
    # top1_avg, top1_std, top5_avg, top5_std, _ = evaluate_accuracy(test_dataloader, model, criterion, device, args)
    input = torch.rand(size).to(device)
    memory_usage = evaluate_memory(path, input, device)
    mean_speed, stdev_speed = evaluate_speed(model, input)
    print(f'mean: {mean_speed} ms, std: {stdev_speed} ms')
    m_flops = evaluate_flops(model, input)
    print(f'Operations per second: {m_flops}MFLOPS')

    return memory_usage, mean_speed, stdev_speed, m_flops
    # return top1_avg, top1_std, top5_avg, top5_std

if __name__ == '__main__':

    args = arg_parser()
    # files = glob.glob(f'{directory_name}/*')
    # files = sorted(files, key = os.path.basename)
    # size = [1, 3, 224, 224]
    # # wandb.login()
    # input = torch.rand(size).to('cuda:0')
    # categorized_mem_profile(files, input, 'cuda:0')
    # # for path in files:
    # #     file_name = os.path.basename(path)
    # #     print(file_name)
    # #     input = torch.rand(size).to(args.device)
    # #     memory_snapshot(path, input, args.device)
    # sys.exit(0)

    device_type = 'cpu' if args.device =='cpu' else 'gpu'

    if device_type == 'gpu':
        device_name = torch.cuda.get_device_name(args.device).removeprefix('NVIDIA GeForce ').removeprefix('Quadro ')#dont .strip()
    elif device_type == 'cpu':
        device_name = 'Intel Xeon E5-2640'

    # wandb.init(project='fusing_layers_zhu', name=f'{args.arch} {device_name} {args.dataset}', config=vars(args))

    directory_name = f'/raid/gpilo/fusing_layers/folded_zhu'
    files = glob.glob(f'{directory_name}/*')
    files = sorted(files, key = os.path.basename)
    # print(directory_name)
    # print(files)
    with open(f'zhu_measures_{device_name}.csv', 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        header = ['Architecture', 'Dataset', 'Removed Layers', 'Device Name', 'Device Type', 'Mean Speed (s)', 'Stdev Speed (s)', 'Time (% of base)', 'MFLOPS', 'Memory Usage (B)']
        writer.writerow(header)
    for path in files:
        file_name = os.path.basename(path)
        print(file_name)
        memory_usage, mean_speed, stdev_speed, m_flops = main(args, path, f'{args.arch}_{args.dataset}_{file_name[-1]}', [1, 3, 224, 224], args.device)
        if file_name[-1]=='0':
            base = mean_speed
        perc_speed = mean_speed/base*100
        with open(f'zhu_measures_{device_name}.csv', 'a', newline='') as csv_file:
            print('writing file')
            writer = csv.writer(csv_file)
            data = [args.arch, args.dataset, file_name[-1], device_name, device_type,mean_speed, stdev_speed, perc_speed, m_flops, memory_usage]
            writer.writerow(data)

        # wandb.log({
        #     'removed_layers': int(file_name[-1]),
        #     'mean_speed': mean_speed,
        #     'stdev_speed': stdev_speed,
        #     'memory_usage': memory_usage,
        #     'm_flops': m_flops
        # })
    
    # wandb.run.finish()
    sys.exit()
