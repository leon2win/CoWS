import math,pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .augmentation import random_waveform_transform,random_spectrogram_transform
class BaseDataset(Dataset):
 def __init__(self,data): self.x=np.concatenate([data[k] for k in data])[:,None,:].astype('float32');self.y=np.concatenate([np.full(len(data[k]),i) for i,k in enumerate(data)])
 def __len__(self): return len(self.y)
 def __getitem__(self,i): return torch.from_numpy(self.x[i]),torch.tensor(self.y[i],dtype=torch.long)
class DatasetAugWaveSpec(BaseDataset):
 def __getitem__(self,i):
  x,_=super().__getitem__(i);return random_waveform_transform(x),random_spectrogram_transform(x).repeat(3,1,1)
def load_from_pkl(name,load,datadir='Data'):
 with (Path(datadir)/name/f'load{load}.pkl').open('rb') as f:return pickle.load(f)
def _split(data,args):
 n=len(next(iter(data.values())))
 if args.num_train+args.num_validation+args.num_test>n: raise ValueError(f'Requested split exceeds {n} samples per class')
 return ({k:v[:args.num_train] for k,v in data.items()},{k:v[args.num_train:args.num_train+args.num_validation] for k,v in data.items()},{k:v[-args.num_test:] for k,v in data.items()})
def load_data(args): return _split(load_from_pkl(args.dataset,args.load,args.datadir),args)
def load_tgt_data(args): return _split(load_from_pkl(args.tgt_data,args.tgt_load,args.datadir),args)
def label_data_indices(args):
 return [c*args.num_train+i for c in range(len(args.labels.split(','))) for i in range(math.ceil(args.num_train*args.label_ratio))]
