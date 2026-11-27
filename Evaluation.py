"""Linear or fine-tuning evaluation of a CoWS waveform checkpoint."""
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader, SubsetRandomSampler
from Model import resnet50_1d
from Preparedata.load_data import BaseDataset, label_data_indices, load_data

def args_parser():
    p=argparse.ArgumentParser();p.add_argument('--datadir',default='Data');p.add_argument('--dataset',default='Bearing');p.add_argument('--load',type=int,default=0);p.add_argument('--num_train',type=int,default=343);p.add_argument('--num_validation',type=int,default=49);p.add_argument('--num_test',type=int,default=98);p.add_argument('--labels',default='0,1,2,3,4,5,6,7,8,9,10,11,12');p.add_argument('--label_ratio',type=float,default=.01);p.add_argument('--mode',choices=['linear_protocol','semi_supervised'],default='linear_protocol');p.add_argument('--checkpoint');p.add_argument('--epochs',type=int,default=40);p.add_argument('--batch_size',type=int,default=128);return p.parse_args()
def accuracy(model,loader,device):
    model.eval(); correct=total=0
    with torch.no_grad():
        for x,y in loader: correct+=(model(x.to(device)).argmax(1).cpu()==y).sum().item();total+=len(y)
    return 100*correct/total
def main(a):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train,val,test=load_data(a);trainset=BaseDataset(train);classes=len(train);model=resnet50_1d(classes).to(device);path=a.checkpoint or f'Checkpoint/CoWS_{a.dataset}_load{a.load}.pth'; state=torch.load(path,map_location='cpu',weights_only=True); missing,_=model.load_state_dict(state,strict=False)
    if set(missing)!={'fc.weight','fc.bias'}: raise RuntimeError(f'Incompatible checkpoint; missing={missing}')
    if a.mode=='linear_protocol':
        for p in model.parameters(): p.requires_grad=False
        for p in model.fc.parameters(): p.requires_grad=True
    loader=DataLoader(trainset,batch_size=a.batch_size,sampler=SubsetRandomSampler(label_data_indices(a)));opt=torch.optim.SGD(filter(lambda p:p.requires_grad,model.parameters()),.1,momentum=.9);lossfn=nn.CrossEntropyLoss()
    for _ in range(a.epochs):
        model.train()
        for x,y in loader: opt.zero_grad();loss=lossfn(model(x.to(device)),y.to(device));loss.backward();opt.step()
    print(f'validation={accuracy(model,DataLoader(BaseDataset(val),batch_size=a.batch_size),device):.2f}% test={accuracy(model,DataLoader(BaseDataset(test),batch_size=a.batch_size),device):.2f}%')
if __name__=='__main__': main(args_parser())
