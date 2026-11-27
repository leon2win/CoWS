"""Compact 1-D/2-D ResNets used by CoWS."""
from torch import nn

class _Block(nn.Module):
    def __init__(self, conv, norm, a, b, stride=1):
        super().__init__(); self.body=nn.Sequential(conv(a,b,3,stride,1,bias=False),norm(b),nn.ReLU(True),conv(b,b,3,1,1,bias=False),norm(b)); self.skip=nn.Identity() if a==b and stride==1 else nn.Sequential(conv(a,b,1,stride,bias=False),norm(b)); self.relu=nn.ReLU(True)
    def forward(self,x): return self.relu(self.body(x)+self.skip(x))

class _ResNet(nn.Module):
    def __init__(self, conv, norm, pool, adaptive, channels, blocks, classes, in_channels):
        super().__init__(); self.stem=nn.Sequential(conv(in_channels,channels[0],7,2,3,bias=False),norm(channels[0]),nn.ReLU(True),pool(3,2,1)); layers=[]; prev=channels[0]
        for stage,(width,count) in enumerate(zip(channels,blocks)):
            layers.append(_Block(conv,norm,prev,width,1 if stage==0 else 2)); layers.extend(_Block(conv,norm,width,width) for _ in range(count-1)); prev=width
        self.layers=nn.Sequential(*layers); self.pool=adaptive(1); self.fc=nn.Linear(channels[-1],classes)
    def forward(self,x): return self.fc(self.pool(self.layers(self.stem(x))).flatten(1))

def resnet18_1d(num_classes=10): return _ResNet(nn.Conv1d,nn.BatchNorm1d,nn.MaxPool1d,nn.AdaptiveAvgPool1d,(64,128,256,512),(2,2,2,2),num_classes,1)
def resnet50_1d(num_classes=10): return _ResNet(nn.Conv1d,nn.BatchNorm1d,nn.MaxPool1d,nn.AdaptiveAvgPool1d,(64,128,256,512),(3,4,6,3),num_classes,1)
def resnet18_2d(num_classes=1000): return _ResNet(nn.Conv2d,nn.BatchNorm2d,nn.MaxPool2d,nn.AdaptiveAvgPool2d,(64,128,256,512),(2,2,2,2),num_classes,3)
def resnet50_2d(num_classes=1000): return _ResNet(nn.Conv2d,nn.BatchNorm2d,nn.MaxPool2d,nn.AdaptiveAvgPool2d,(64,128,256,512),(3,4,6,3),num_classes,3)
