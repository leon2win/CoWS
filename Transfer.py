"""Fine-tune a CoWS waveform encoder on a target-machine pickle dataset."""
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from Model import resnet50_1d
from Preparedata.load_data import BaseDataset, load_tgt_data

def parse_args():
    p=argparse.ArgumentParser();p.add_argument('--datadir',default='Data');p.add_argument('--src_data',default='Bearing');p.add_argument('--src_load',type=int,default=0);p.add_argument('--tgt_data',default='HUSTBearing');p.add_argument('--tgt_load',type=int,default=0);p.add_argument('--num_train',type=int,default=10);p.add_argument('--num_validation',type=int,default=100);p.add_argument('--num_test',type=int,default=100);p.add_argument('--batch_size',type=int,default=256);p.add_argument('--epochs',type=int,default=40);p.add_argument('--checkpoint');return p.parse_args()
def score(model,loader,device):
    model.eval();right=total=0
    with torch.no_grad():
        for x,y in loader: right+=(model(x.to(device)).argmax(1).cpu()==y).sum().item();total+=len(y)
    return 100*right/total
def main(a):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train,val,test=load_tgt_data(a);classes=len(train);model=resnet50_1d(classes).to(device);path=a.checkpoint or f'Checkpoint/CoWS_{a.src_data}_load{a.src_load}.pth';missing,_=model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=False)
    if set(missing)!={'fc.weight','fc.bias'}: raise RuntimeError(f'Incompatible checkpoint; missing={missing}')
    opt=torch.optim.SGD(model.parameters(),.01,momentum=.9,weight_decay=5e-4);lossfn=nn.CrossEntropyLoss();loader=DataLoader(BaseDataset(train),batch_size=a.batch_size,shuffle=True)
    for _ in range(a.epochs):
        model.train()
        for x,y in loader: opt.zero_grad();loss=lossfn(model(x.to(device)),y.to(device));loss.backward();opt.step()
    print(f'target={a.tgt_data} validation={score(model,DataLoader(BaseDataset(val),batch_size=a.batch_size),device):.2f}% test={score(model,DataLoader(BaseDataset(test),batch_size=a.batch_size),device):.2f}%')
if __name__=='__main__': main(parse_args())
