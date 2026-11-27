"""CoWS pre-training: align paired wave and spectrogram representations."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from Model import resnet18_1d,resnet18_2d,resnet50_1d,resnet50_2d
from Preparedata.load_data import DatasetAugWaveSpec,load_data
class CoWS(nn.Module):
 def __init__(self,dim=256,backbone='resnet50'):
  super().__init__();a,b=(resnet18_1d,resnet18_2d) if backbone=='tiny' else (resnet50_1d,resnet50_2d);self.backbone_wave=a(512);self.backbone_spec=b(512);self.backbone_wave.fc=nn.Identity();self.backbone_spec.fc=nn.Identity();self.projection_wave=nn.Linear(512,dim);self.projection_spec=nn.Linear(512,dim);self.logit_scale=nn.Parameter(torch.tensor(0.))
 def forward(self,wave,spec):
  wave=F.normalize(self.projection_wave(self.backbone_wave(wave)),dim=-1);spec=F.normalize(self.projection_spec(self.backbone_spec(spec)),dim=-1);logits=wave@spec.T*self.logit_scale.exp();target=torch.arange(len(wave),device=wave.device);return (F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))/2
def parse_args():
 p=argparse.ArgumentParser();p.add_argument('--datadir',default='Data');p.add_argument('--dataset',default='Bearing');p.add_argument('--load',type=int,default=0);p.add_argument('--num_train',type=int,default=343);p.add_argument('--num_validation',type=int,default=49);p.add_argument('--num_test',type=int,default=98);p.add_argument('--epochs',type=int,default=400);p.add_argument('--batch_size',type=int,default=128);p.add_argument('--lr',type=float,default=.1);p.add_argument('--dim',type=int,default=256);p.add_argument('--workers',type=int,default=2);return p.parse_args()
def main(args):
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');data,_,_=load_data(args);loader=DataLoader(DatasetAugWaveSpec(data),batch_size=args.batch_size,shuffle=True,drop_last=True,num_workers=args.workers);model=CoWS(args.dim).to(device);opt=torch.optim.SGD(model.parameters(),args.lr,momentum=.9,weight_decay=5e-4)
 for epoch in range(args.epochs):
  losses=[]
  for wave,spec in loader: opt.zero_grad();loss=model(wave.to(device),spec.to(device));loss.backward();opt.step();losses.append(loss.item())
  print(f'epoch {epoch+1}/{args.epochs}: loss={sum(losses)/len(losses):.4f}')
 Path('Checkpoint').mkdir(exist_ok=True);torch.save(model.backbone_wave.state_dict(),f'Checkpoint/CoWS_{args.dataset}_load{args.load}.pth')
if __name__=='__main__': main(parse_args())
