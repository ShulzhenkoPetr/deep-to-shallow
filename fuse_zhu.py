import copy
import re
from torch import nn
import fold 
import torch
import glob
import os

def fuse_swint_layer(name, model, device):
  namespace = {'model': model, 'device': device, 'torch':torch, 'fold': fold, 'nn': nn}
  exec(f'''
fc1 = model.{name}[0]
fc2 = model.{name}[3]
fused_fc = fold.calculate_equivalent_fc_layer(fc1,fc2,device)
model.{name}[0] = fused_fc
model.{name}[3] = nn.Identity()
''', namespace)
  return

def fuse_swint(model, device):
  def numrepl(matchobj):
    return f'[{matchobj.group(0)[1]}]'
  fused_model = copy.deepcopy(model)
  relu_list = []
  for name, layer in fused_model.named_modules():
    if isinstance(layer, (nn.Identity)):
      pattern = r'\.[0-9]'  
      name = re.sub(pattern=pattern, repl=numrepl, string=name)
      # print(name)
      relu_list.append(name)

  for relu in relu_list:
    # print(relu)
    # namespace = {'model': fused_model}
    # exec(f'print(model.{relu})')
    fuse_swint_layer(relu[:-3], fused_model, device)

  return fused_model

if __name__=='__main__':

  directory_name = f'/raid/gpilo/fusing_layers/swint_cifar10'
  files = glob.glob(f'{directory_name}/*')
  files = sorted(files, key = os.path.basename)

  for path in files:
    # print(path)
    model = torch.load(path)
    fused_model = fuse_swint(model, 'cuda')
    torch.save(fused_model,f'/raid/gpilo/fusing_layers/folded_zhu/it_{path[-1]}_Iden_{path[-1]}')

