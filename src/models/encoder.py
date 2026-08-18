import torch 
import torch.nn as nn
import torchvision.models as models 

class ResnetEncoder(nn.Module): 
    def __init__(self): 
        super().__init__()
        self.resnet=models.resnet34(weights=models.ResNet34_Weights.DEFAULT)

        self.initial=nn.Sequential( 
            self.resnet.conv1,
            self.resnet.bn1, 
            self.resnet.relu 
        )

        self.maxpool = self.resnet.maxpool 

        self.layer1=self.resnet.layer1 

        self.layer2=self.resnet.layer2

        self.layer3=self.resnet.layer3



    def forward(self,x):

        x0=self.initial(x) 

        x1=self.maxpool(x0)

        x1=self.layer1(x1) 
        x2=self.layer2(x1)
        x3=self.layer3(x2)

        return  x0,x1,x2,x3