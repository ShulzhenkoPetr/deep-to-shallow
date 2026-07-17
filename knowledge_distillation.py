import torch
from enum import Enum
from torch import nn
import torch.distributed as dist
import time
import fold
from opt import get_args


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


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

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

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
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

def check_diff(output, target):
    with torch.no_grad():
        diff = torch.mean(torch.max(torch.abs(output-target), dim=0).values) 

    return diff


def train(num_batches, target_model, model, criterion, optimizer, epoch, device, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    diff = AverageMeter('Diff', ':.4e')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        num_batches,
        [batch_time, data_time, losses, diff, top5],
        prefix="Epoch: [{}]".format(epoch))

    model.to(device)
    # switch to train mode
    model.train()

    end = time.time()
    for i in range(num_batches):
        # images: [B,3,224,224]
        # target: [B]

        # measure data loading time
        data_time.update(time.time() - end)

        # move data to the same device as model
        images = torch.randn((64,model.in_channels, 10,10)).to(device)
        target = target_model(images)

        # compute output
        output = model(images)
        loss = criterion(output, target)

        # measure accuracy and record loss
        difference = check_diff(output, target)
        
        losses.update(loss.item(), images.size(0))
        diff.update(difference, images.size(0))
        # top5.update(acc5[0], images.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i + 1)
    
    return losses.avg

def main():
    args = get_args().parse_args()
    # model = torch.load('/raid/vquetu/EASIER_models/CIFAR-10_ResNet-18/EASIER_CIFAR-10_ResNet-18_iteration10').to('cuda')
    # conv1 = model.layer3[1].conv1
    # bn1 = model.layer3[1].bn1
    # conv2 = model.layer3[1].conv2
    # bn2 = model.layer3[1].bn2

    # conv1 = fold.fuse_conv_and_bn(conv1, bn1, 'cuda')
    # conv2 = fold.fuse_conv_and_bn(conv2, bn2, 'cuda')

    # random numbers realistic example padd1=1 str1=1 padd2=1 str2=1
    # conv1 = nn.Conv2d(in_channels=256,out_channels=256,kernel_size=3, padding=1, stride=1)
    # conv2 = nn.Conv2d(in_channels=256,out_channels=256,kernel_size=3, padding=1, stride=1)
    
    # # small conv padd1=1 str1=2 padd2=1 str2=1 
    conv1 = nn.Conv2d(in_channels=5,out_channels=10,kernel_size=3, padding=1, stride=2)
    conv2 = nn.Conv2d(in_channels=10,out_channels=10,kernel_size=3, padding=1, stride=1)
    

    # small conv padd1=1 str1=1 padd2=1 str2=1 @ep10 loss 4e-03 diff 0.14
    # conv1 = nn.Conv2d(in_channels=5,out_channels=10,kernel_size=3, padding=1, stride=1)
    # conv2 = nn.Conv2d(in_channels=10,out_channels=10,kernel_size=3, padding=1, stride=1)
    

    # small conv padd1=2 str1=1 padd2=0 str2=1  @ep10 loss 1e-12 diff 1e-6 
    # conv1 = nn.Conv2d(in_channels=5,out_channels=10,kernel_size=3, padding=2, stride=1)
    # conv2 = nn.Conv2d(in_channels=10,out_channels=10,kernel_size=3, padding=0, stride=1)
    
    target = nn.Sequential(conv1, conv2).to('cuda')
    conv_eq = nn.Conv2d(in_channels=conv1.in_channels, 
                        out_channels=conv2.out_channels, 
                        kernel_size=(5,5), 
                        padding=2, 
                        stride=conv1.stride,
                        bias=True).to('cuda')
    # new_conv = nn.Sequential(conv_eq, nn.ReLU())
    criterion = nn.MSELoss(reduction='mean')
    optimizer = torch.optim.Adam(params=conv_eq.parameters(), 
                                 lr=1e-5,
                                 betas=(0.9, 0.999),
                                 eps=1e-8,
                                 weight_decay=0)
    num_batches = 3000
    num_epochs = 90
    for epoch in range(num_epochs):
        loss = train(num_batches, target, conv_eq, criterion, optimizer, epoch, 'cuda', args)

if __name__ == '__main__':
    main()