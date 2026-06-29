import torch
import torch.nn as nn
class SmallCNN(nn.Module):
    def __init__(self,inputdim = 3, outputdim = 128):
        super().__init__()
        self.Conv2d1 = nn.Conv2d(inputdim,128,kernel_size=2,padding=1)
        self.batchnorm1 = nn.BatchNorm2d(128)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2,stride=2)

        self.Conv2d2 = nn.Conv2d(128, 512, kernel_size=2,padding=1)
        self.batchnorm2 = nn.BatchNorm2d(512)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv2d3 = nn.Conv2d(512, outputdim, kernel_size=2,padding=1)
        self.batchnorm3 = nn.BatchNorm2d(outputdim)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.relu = nn.ReLU(inplace=True)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(4*4*128,outputdim)

        self.project1 = nn.Linear(outputdim, 512)
        self.project2 = nn.Linear(512, 128)

    def forward(self,x):

        x = self.Conv2d1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.maxpool1(x)

        x = self.Conv2d2(x)
        x = self.batchnorm2(x)
        x = self.relu(x)
        x = self.maxpool2(x)

        x = self.Conv2d3(x)
        x = self.batchnorm3(x)
        x = self.relu(x)
        x = self.maxpool3(x)

        x = self.flatten(x)
        x = self.linear(x)

        x = self.project1(x)
        x = self.relu(x)
        x = self.project2(x)

        return x


x = torch.zeros((1, 3, 32, 32))  # batch=1, 通道3, 34x34
model = SmallCNN(inputdim=3, outputdim=128)  # 只传数字参数
out = model(x)