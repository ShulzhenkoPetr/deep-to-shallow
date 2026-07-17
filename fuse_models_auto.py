import os 
import sys
from opt import get_args
import torch
import pickle
import random
import numpy as np
import re 
import fold
from models.ResNet import ResNet, BasicBlock, ResNet_orig
from models.Mobilenetv2 import MobileNetV2
from torch import nn
from averages import evaluate
from  datasets import get_dataset


def set_seed(seed):
  ## SEEDING
  random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  np.random.seed(seed)
  torch.use_deterministic_algorithms(True, warn_only=True)
  torch.backends.cudnn.benchmark = False
  os.environ["CUBLAS_WORKSPACE_CONFIG"]=":16:8"
  return


def inside_block_fusion(model, device, name):
  namespace = {'model': model, 'device': device, 'torch':torch, 'fold': fold, 'nn': nn, 'test': None}
  # print(name)
  exec(f'test = isinstance(model.{name+"downsample"}, nn.Sequential)', namespace)
  exec(f'''
conv = model.{name+"conv1"}
if isinstance(model.{name+"bn1"}, nn.BatchNorm2d):
  bn = model.{name+"bn1"}
  fused_conv = fold.fuse_conv_and_bn(conv, bn, device)
  model.{name + "conv1"} = fused_conv
  model.{name + "bn1"} = nn.Identity()
''', namespace)

  exec(f'''
conv = model.{name+"conv2"}
if isinstance(model.{name+"bn2"}, nn.BatchNorm2d):
  bn = model.{name+"bn2"}
  fused_conv = fold.fuse_conv_and_bn(conv, bn, device)
  model.{name + "conv2"} = fused_conv
  model.{name + "bn2"} = nn.Identity()
''', namespace)


  exec(f'''
conv1 = model.{name+"conv1"}
conv2 = model.{name+"conv2"}
# print(conv1.bias.shape)
# print(conv2.bias.shape)
fused_conv = fold.calculate_equivalent_convolutional_layer(conv1, conv2, device)
model.{name+"conv1"} = nn.Identity()
model.{name+"conv2"}= fused_conv
# print(fused_conv.bias.shape)
''',namespace)
  # sum the downsample layer

#   if namespace['test']==True:

#     exec(f'''
# conv = model.{name+"downsample[0]"}
# if isinstance(model.{name+"downsample[1]"}, nn.BatchNorm2d):
#   bn = model.{name+"downsample[1]"}
#   fused_conv = fold.fuse_conv_and_bn(conv, bn, device)
#   model.{name + "downsample[0]"} = fused_conv
#   model.{name + "downsample[1]"} = nn.Identity()
# ''', namespace)
#     # print('one')
#     exec(f'''
# conv = model.{name+"conv2"}
# dwsl = model.{name+"downsample[0]"}
# if conv.bias is None:
#   conv_bias = torch.zeros(conv.out_channels).to(device)
# else:
#   conv_bias = conv.bias
# if dwsl.bias is None:
#   dwsl_bias = torch.zeros(dwsl.out_channels).to(device)
# else:
#   dwsl_bias = dwsl.bias
# # print(dwsl_bias.shape, conv_bias.shape)
# # print(dwsl.weight.shape, conv.weight.shape)
# weight_sum = conv.weight + dwsl.weight
# bias_sum = conv_bias + dwsl_bias
# model.{name+"conv2"}.weight = nn.Parameter(weight_sum)
# model.{name+"conv2"}.bias = nn.Parameter(bias_sum)
# model.{name+"downsample[0]"}= nn.Identity()
# ''',namespace)
#     # print('two')
#   else:

#     exec(f'''
# identity = torch.eye(model.{name+"conv2"}.weight.shape[0],model.{name+"conv2"}.weight.shape[1]).unsqueeze(-1).unsqueeze(-1).to(device)
# conv = model.{name+"conv2"}
# weight_sum = conv.weight + identity
# model.{name+"conv2"}.weight = nn.Parameter(weight_sum)
# ''',namespace)

  return

# TRY AGAIN
def between_block_fusion(model, device, name1, name2):
  '''
  This function uses exec to apply fold to layers belonging to two consecutive blocks.
  Then the entire first block is removed so as to not account for the skip connection. 
  For this reason it is necessary to check that the previous block was already fused 
  inside, by checking if conv1 is an identity.
  '''
  namespace = {'model': model, 'device': device, 'torch':torch, 'fold': fold, 'nn': nn, 'test': None}
  # print(name1, name2)
  exec(f'test = isinstance(model.{name1+"conv1"}, nn.Identity)', namespace)

  if namespace['test']==True:

    exec(f'''
conv = model.{name1+"conv2"}
if isinstance(model.{name1+"bn2"}, nn.BatchNorm2d):
  bn = model.{name1+"bn2"}
  fused_conv = fold.fuse_conv_and_bn(conv, bn, device)
  model.{name1 + "conv2"} = fused_conv
  model.{name1 + "bn2"} = nn.Identity()
''', namespace)

    exec(f'''
conv = model.{name2+"conv2"}
if isinstance(model.{name2+"bn1"}, nn.BatchNorm2d):
  bn = model.{name2+"bn1"}
  fused_conv = fold.fuse_conv_and_bn(conv, bn, device)
  model.{name2 + "conv1"} = fused_conv
  model.{name2 + "bn1"} = nn.Identity()
''', namespace)
    
    exec(f'''
conv1 = model.{name1+"conv2"}
conv2 = model.{name2+"conv2"}
# print(conv1.weight.shape)
# print(conv2.weight.shape)
fused_conv = fold.calculate_equivalent_convolutional_layer(conv1, conv2, device)
model.{name1+"conv2"} = nn.Identity()
model.{name2+"conv2"} = fused_conv
# print(fused_conv.weight.shape)

model.{name1[:-1]} = nn.Identity()
''',namespace)
    
    # exec(f'model.{name1[:-1]} == nn.Identity()')

  else:

    print(f'fold not performed for layers {name1}, {name2}')

  return

# i should first do relu1 s then relu2 s
def fuse_resnet(model, device):
  def numrepl(matchobj):
    return f'[{matchobj.group(0)[1]}]'
  # something to analize the network
  relu_list = []
  for name, layer in model.named_modules():
    if isinstance(layer, (nn.Identity)):
      #  is this enough?
      #probably the name needs to be changed
      pattern = r'\.[0-9]'  
      name = re.sub(pattern=pattern, repl=numrepl, string=name)
      relu_list.append(name)
  # something to fuse the right layers
  # I will need exec to adapt this code

  count = 0

  for i in range(len(relu_list)):
  # for relu in relu_list:
    if relu_list[i][-1] =='1':
      inside_block_fusion(model, device, relu_list[i][:-5])
      with open(f'/raid/gpilo/fusing_layers/fused_models/CIFAR-10_ResNet-18/fused_layers{count+1}', 'wb') as f:
        pickle.dump(model, f)
      count += 1

  # for i in range(len(relu_list)-1):
  #   if relu_list[i][-1] =='2':
  #     between_block_fusion(model, device, relu_list[i][:-5], relu_list[i+1][:-5]) 
  #     with open(f'/raid/gpilo/fusing_layers/fused_models/CIFAR-10_ResNet-18/fused_layers{count+1}', 'wb') as f:
  #       pickle.dump(model, f)
  #     count += 1

  return


if __name__ == '__main__':

  from collections import OrderedDict
  from typing import Dict, Callable

  args = get_args().parse_args()
  set_seed(42)
  cuda = "cuda"
  device = torch.device(cuda)
  neval_batches = 1000
  _, _, test_dl =get_dataset(args, 0)
  
  model = torch.load('/raid/vquetu/EASIER_models/CIFAR-10_ResNet-18/EASIER_CIFAR-10_ResNet-18_iteration10').to(device)
  # CIFAR10

  # print('pre-fuse')
  # top1, top5 = evaluate(model, test_dl, device, neval_batches)
  # print(top1, top5)

  # print(model)

  # print('fuse')
  # fuse_resnet(model, device)
  # print(model)


  # print('post-fuse')

  # top1, top5 = evaluate(model, test_dl, device, neval_batches)

  # print(top1, top5)

  # sys.exit(0)


#############TEST@@#####################

  print('baseline')
  x = torch.rand(32,64,32,32).to('cuda')
  conv1 = model.layer2[0].conv1
  bn1 = model.layer2[0].bn1
  conv2 = model.layer2[0].conv2
  bn2 = model.layer2[0].bn2
  relu1 = model.layer2[0].relu1
  relu2 = model.layer2[0].relu2
  downsample = model.layer2[0].downsample
  identity = x

  out_base = conv1(x)
  out_base = bn1(out_base)
  # out_base = relu1(out_base)

  out_base = conv2(out_base)
  out_base = bn2(out_base)

  if downsample is not None:
      identity = downsample(x)
  print('inp=',x.shape)
  print('out=',out_base.shape)
  print('skp=',identity.shape)
  # out_base += identity
  # out_base = relu2(out_base)
  print(conv1.weight.shape)
  print(conv2.weight.shape)

  print('simulated_fuse')

  convbn1 = fold.fuse_conv_and_bn(conv1, bn1, 'cuda')
  convbn2 = fold.fuse_conv_and_bn(conv2, bn2, 'cuda')



  if conv1.bias is None:
      conv1_bias = torch.zeros(conv1.out_channels).to('cuda')
  else:
      conv1_bias = conv1.bias

  if conv2.bias is None:
      conv2_bias = torch.zeros(conv2.out_channels).to('cuda')
  else:
      conv2_bias = conv2.bias

  conv_eq_weight_data = torch.conv2d(conv1.weight.data.permute(1, 0, 2, 3),
                                  conv2.weight.data.flip(-1, -2),
                                  padding=[conv2.kernel_size[0] - 1, conv2.kernel_size[0] - 1]).permute(1, 0, 2, 3).to('cuda')
  conv_eq = nn.Conv2d(in_channels=conv1.in_channels,
                      out_channels=conv2.out_channels,
                      kernel_size=3,
                      padding=conv1.padding[0],
                      stride=conv1.stride[0],
                      # bias=False
                      ).to('cuda')
  # print(conv_eq_weight_data[:,:,1:4,1:4].shape)
  conv_eq.weight = nn.Parameter(conv_eq_weight_data[:,:,1:4,1:4])
  bias_eq = conv2(torch.ones(1, conv1.out_channels, * conv2.kernel_size).to('cuda') * conv1_bias[None, :, None, None]).sum(dim=(0,2,3)).to('cuda') + conv2_bias
  # bias_eq = conv2(torch.ones(1, conv1.out_channels, * conv2.kernel_size).to('cyda') * conv1_bias[None, :, None, None]).flatten().to('cuda')    
  conv_eq.bias = nn.Parameter(bias_eq)

  out_sim = conv_eq(x)


  if downsample is not None:
      identity = downsample(x)
  print('inp=',x.shape)
  print('out=',out_base.shape)
  print('skp=',identity.shape)
  # out_sim += identity
  # out_sim = relu2(out_sim)
  print(conv_eq.weight.shape)





  print('after-fuse')
  fuse_resnet(model, device)
  # print(model)
  conv2 = model.layer2[0].conv2
  conv1 = model.layer2[0].conv1
  bn1 = model.layer2[0].bn1
  conv2 = model.layer2[0].conv2
  bn2 = model.layer2[0].bn2
  relu1 = model.layer2[0].relu1
  relu2 = model.layer2[0].relu2
  downsample = model.layer2[0].downsample
  identity = x

  out_fuse = conv1(x)
  print('out1=',out_base.shape)
  out_fuse = bn1(out_fuse)
  print('out2=',out_base.shape)
  out_fuse = relu1(out_fuse)
  print('out3=',out_base.shape)
  out_fuse = conv2(out_fuse)
  print('out4=',out_base.shape)
  out_fuse = bn2(out_fuse)
  print('out5=',out_fuse.shape)
  if downsample is not None:
      identity = downsample(x)
  print('inp=',x.shape)
  print('out=',out_fuse.shape)
  print('skp=',identity.shape)
  # out_fuse += identity
  out_fuse = relu2(out_fuse)
  # print(conv1.weight.shape)
  print(conv2.weight.shape)

  print(torch.allclose(out_base, out_sim))
  print(torch.allclose(out_base, out_fuse))
